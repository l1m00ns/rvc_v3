"""Offline RVC inference engine (chunked pipeline, retrieval, formant, ONNX)."""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal

from ..core.audio import resample_audio
from ..core.runtime import select_device
from . import f0 as f0_mod
from .checkpoint import (
    inspect_onnx,
    load_synthesizer_from_checkpoint,
)
from .hubert import get_hubert
from .index import load_index

logger = logging.getLogger(__name__)

SR = 16000
WINDOW = 160
_SEED_LOCK = threading.Lock()


@dataclass
class ConvertParams:
    model_path: str = ""
    index_path: str | None = None
    speaker_id: int = 0
    pitch: int = 0
    f0_method: str = "harvest"
    index_rate: float = 0.75
    rms_mix_rate: float = 1.0
    protect: float = 0.33
    resample_sr: int = 0
    formant: float = 0.0
    filter_radius: int = 3
    seed: int | None = None

    def normalized(self) -> "ConvertParams":
        data = asdict(self)
        data["speaker_id"] = int(self.speaker_id)
        data["pitch"] = int(max(-48, min(48, int(self.pitch))))
        data["index_rate"] = float(max(0.0, min(1.0, float(self.index_rate))))
        data["rms_mix_rate"] = float(max(0.0, min(1.0, float(self.rms_mix_rate))))
        data["protect"] = float(max(0.0, min(0.5, float(self.protect))))
        data["formant"] = float(max(-12.0, min(12.0, float(self.formant))))
        data["resample_sr"] = int(self.resample_sr) if int(self.resample_sr) >= 16000 else 0
        data["filter_radius"] = int(max(0, min(7, int(self.filter_radius))))
        return ConvertParams(**data)


class LoadedModel:
    """A loaded RVC/ONNX model with its metadata."""

    def __init__(self, path: str | Path, device: torch.device, is_half: bool = False, preferred_fp32: bool = False):
        self.path = str(Path(path).resolve())
        self.device = device
        self.is_half = bool(is_half)
        self.kind = "onnx" if self.path.lower().endswith(".onnx") else "pth"
        self.net_g = None
        self.onnx_session = None
        self.onnx_inputs: dict[str, dict[str, Any]] = {}
        self.onnx_has_f0 = False
        self.load_error: str | None = None
        if self.kind == "onnx":
            self._load_onnx()
        else:
            self._load_pth()
        self.lock = threading.RLock()

    def _load_pth(self) -> None:
        net, meta = load_synthesizer_from_checkpoint(
            self.path, device=self.device, is_half=self.is_half, keep_enc_q=False, remove_weight_norm=True
        )
        self.net_g = net
        self.meta = meta
        self.version = meta["version"]
        self.f0 = int(meta["f0"])
        self.sr = int(meta["sr"])
        self.n_spk = max(1, int(meta.get("n_spk") or 1))
        self.speakers = meta.get("speakers") or [{"id": 0, "name": "Speaker 0"}]
        self.emb_channels = 256 if self.version == "v1" else 768

    def _load_onnx(self) -> None:
        import onnxruntime as ort

        meta = inspect_onnx(self.path)
        providers = ["CPUExecutionProvider"]
        if self.device.type == "cuda":
            avail = ort.get_available_providers()
            if "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.onnx_session = ort.InferenceSession(self.path, providers=providers)
        self.meta = meta
        self.version = meta["version"]
        self.f0 = int(meta["f0"])
        self.raw_version = str(meta.get("raw_version", "2"))
        self.sr = int(meta["sr"])
        self.n_spk = 1
        self.speakers = [{"id": 0, "name": "Speaker 0"}]
        self.emb_channels = int(meta.get("emb_channels") or (256 if self.version == "v1" else 768))
        self.onnx_inputs = {i.name: i for i in self.onnx_session.get_inputs()}
        self.onnx_has_f0 = any(k in self.onnx_inputs for k in ("pitch", "pitchf", "nsff0"))

    @property
    def info_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "version": self.version,
            "f0": self.f0,
            "sr": self.sr,
            "n_spk": self.n_spk,
            "speakers": self.speakers,
            "emb_channels": self.emb_channels,
            "device": str(self.device),
            "is_half": self.is_half,
        }

    def infer_onnx(
        self,
        feats: np.ndarray,
        p_len: int,
        coarse: np.ndarray | None,
        fine: np.ndarray | None,
        sid: int,
    ) -> np.ndarray:
        """Run the ONNX synthesizer.

        *feats* has shape (T, D) already interpolated to 100 Hz.
        """
        name_map = {name.lower(): name for name in self.onnx_inputs}
        feeds: dict[str, np.ndarray] = {}

        def put(name_options: list[str], value: np.ndarray, cast_to_dtype: str | None = None):
            for option in name_options:
                if option in name_map:
                    real = name_map[option]
                    info = self.onnx_inputs[real]
                    dtype = info.type
                    if dtype == "tensor(float16)" or cast_to_dtype == "float16":
                        value = value.astype(np.float16)
                    elif dtype == "tensor(float)":
                        value = value.astype(np.float32)
                    elif dtype == "tensor(int64)":
                        value = value.astype(np.int64)
                    elif dtype == "tensor(int32)":
                        value = value.astype(np.int32)
                    elif dtype == "tensor(bool)":
                        value = value.astype(bool)
                    feeds[real] = value
                    return

        feats32 = np.ascontiguousarray(feats[:p_len][None, :, :], dtype=np.float32)
        put(["feats", "phone", "hubert_features", "features"], feats32)
        put(["p_len", "phone_lengths", "lengths", "length"], np.array([p_len], dtype=np.int64))
        put(["sid", "speaker_id", "speaker"], np.array([int(sid)], dtype=np.int64))
        if self.onnx_has_f0 and coarse is not None and fine is not None:
            c = np.ascontiguousarray(coarse[:p_len][None, :], dtype=np.int64)
            f = np.ascontiguousarray(fine[:p_len][None, :], dtype=np.float32)
            put(["pitch", "pitch_coarse"], c)
            put(["pitchf", "nsff0", "pitch_fine"], f)

        # Some alternative exports need a dummy zero feature/len "cycle" input; ignore unknown names.
        try:
            outputs = self.onnx_session.run(None, feeds)
        except Exception as exc:
            raise RuntimeError(
                "Échec de l'inférence ONNX. Entrées du modèle: "
                + ", ".join(f"{k}({v.type})" for k, v in self.onnx_inputs.items())
                + f" — {exc}"
            ) from exc
        out = np.asarray(outputs[0])
        while out.ndim > 1:
            out = out[0]
        return np.clip(out.astype(np.float32), -1.0, 1.0)


class RVCInferenceEngine:
    """High-level RVC engine: model cache + offline conversion pipeline."""

    def __init__(self, engine_tag: str = "main"):
        self.engine_tag = engine_tag
        self.device, self.is_half = select_device()
        self.preferred_fp32 = str(self.device) == "cpu" or not self.is_half
        self._models: dict[str, LoadedModel] = {}
        self._models_lock = threading.RLock()
        self._convert_lock = threading.RLock()
        self.x_pad, self.x_query, self.x_center, self.x_max = self._quality_params()
        # A high-pass filter removes DC/sub-audio rumble before HuBERT sees it.
        self._bh, self._ah = signal.butter(5, 48, btype="high", fs=SR)

    def _quality_params(self) -> tuple[float, float, float, float]:
        if self.device.type == "cuda" and self.is_half:
            return 3.0, 10.0, 60.0, 65.0
        return 1.0, 6.0, 38.0, 41.0

    def reconfigure(self, preferred: str | None = None) -> None:
        with self._models_lock:
            self.device, self.is_half = select_device(preferred)
            self._models.clear()
        self.x_pad, self.x_query, self.x_center, self.x_max = self._quality_params()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_model(self, path: str | Path) -> LoadedModel:
        key = str(Path(path).resolve())
        try:
            st = Path(key).stat()
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            stamp = None
        with self._models_lock:
            loaded = self._models.get(key)
            if loaded is not None and stamp is not None and getattr(loaded, "file_stamp", None) != stamp:
                # The file changed on disk (re-import / overwrite): reload it.
                loaded = None
            if loaded is None:
                loaded = LoadedModel(
                    key,
                    device=self.device,
                    is_half=self.is_half,
                    preferred_fp32=self.preferred_fp32,
                )
                loaded.file_stamp = stamp
                self._models[key] = loaded
            return loaded

    def unload(self, path: str | Path | None = None) -> None:
        with self._models_lock:
            if path is None:
                self._models.clear()
            else:
                self._models.pop(str(Path(path).resolve()), None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def loaded_models(self) -> list[str]:
        with self._models_lock:
            return list(self._models.keys())

    # ------------------------------------------------------------------ helpers
    def _speaker_id(self, model: LoadedModel, requested: int) -> int:
        sid = int(requested)
        if model.kind == "pth":
            if sid < 0 or sid >= model.n_spk:
                raise ValueError(f"ID de locuteur invalide: {sid} (0 à {model.n_spk - 1})")
        else:
            sid = 0
        return sid

    def _extract_features(self, audio16k: np.ndarray, model: LoadedModel) -> torch.Tensor:
        hubert = get_hubert(device=self.device, is_half=self.is_half)
        feats_np = hubert.extract(audio16k, model.version)
        return torch.from_numpy(feats_np)

    def _apply_retrieval(
        self,
        feats: torch.Tensor,
        index_path: str | None,
        index_rate: float,
    ) -> torch.Tensor:
        if index_rate <= 0 or not index_path:
            return feats
        try:
            idx_path = Path(index_path)
            if not idx_path.is_file():
                logger.warning("Index introuvable: %s", idx_path)
                return feats
            index = load_index(idx_path)
            arr = feats.cpu().numpy().astype(np.float32)
            blended = index.blend(arr, index_rate, k=8)
            if blended is not arr:
                return torch.from_numpy(blended)
        except Exception:
            logger.warning("Recherche par index impossible:\n%s", traceback.format_exc())
        return feats

    def _infer_segment_pth(
        self,
        model: LoadedModel,
        net_g: torch.nn.Module,
        audio_seg: np.ndarray,
        coarse: np.ndarray,
        fine: np.ndarray,
        params: ConvertParams,
        index_obj: Any = None,
        sid_value: int = 0,
        formant_factor: float = 1.0,
    ) -> np.ndarray:
        """Convert one 16 kHz chunk (already padded by the caller where needed)."""
        feats = self._extract_features(audio_seg, model)
        if params.protect < 0.5:
            feats0 = feats.clone()
        else:
            feats0 = None
        if index_obj is not None and params.index_rate > 0:
            blended = index_obj.blend(feats.numpy().astype(np.float32), params.index_rate, k=8)
            feats = torch.from_numpy(blended)
        feats = feats.unsqueeze(0)  # [1, T, D]
        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        if feats0 is not None:
            feats0 = F.interpolate(feats0.unsqueeze(0).permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

        p_len = audio_seg.shape[0] // WINDOW
        if feats.shape[1] < p_len:
            p_len = int(feats.shape[1])
        p_len = min(p_len, len(coarse), len(fine))
        if p_len <= 0:
            return np.zeros(0, dtype=np.float32)
        feats = feats[:, :p_len, :]
        pitch_t = torch.from_numpy(coarse[:p_len].astype(np.int64)).unsqueeze(0).to(self.device)
        pitchf_t = torch.from_numpy(fine[:p_len].astype(np.float32)).unsqueeze(0).to(self.device)
        if self.is_half:
            feats = feats.half()
            pitchf_t = pitchf_t.half()
        if feats0 is not None:
            feats0 = feats0[:, :p_len, :]
            if self.is_half:
                feats0 = feats0.half()
            pitchff = pitchf_t.clone()
            pitchff[pitchf_t > 0] = 1
            pitchff[pitchf_t < 1] = params.protect
            pitchff = pitchff.unsqueeze(-1)
            feats = (feats * pitchff + feats0 * (1 - pitchff)).to(feats0.dtype)
        p_len_t = torch.tensor([p_len], device=self.device, dtype=torch.long)
        sid_t = torch.tensor([sid_value], device=self.device, dtype=torch.long)
        n_res = None
        if formant_factor != 1.0:
            n_res = torch.tensor([max(1, int(math.ceil(p_len * formant_factor)))], device=self.device, dtype=torch.long)
        with torch.inference_mode():
            synthesized = net_g.infer(feats, p_len_t, pitch_t, pitchf_t, sid_t, return_length2=n_res)[0]
        audio1 = synthesized[0, 0].detach().to(device="cpu", dtype=torch.float32).numpy()
        if formant_factor != 1.0:
            target_len = int(round(len(audio_seg) / SR * model.sr))
            audio1 = _resample_to_length(audio1, target_len)
        return audio1.astype(np.float32)

    def _infer_segment_onnx(
        self,
        model: LoadedModel,
        audio_seg: np.ndarray,
        coarse: np.ndarray | None,
        fine: np.ndarray | None,
        params: ConvertParams,
        index_obj: Any = None,
        sid_value: int = 0,
    ) -> np.ndarray:
        feats = self._extract_features(audio_seg, model)
        if params.protect < 0.5:
            feats0 = feats.clone()
        else:
            feats0 = None
        if index_obj is not None and params.index_rate > 0:
            feats = torch.from_numpy(index_obj.blend(feats.numpy().astype(np.float32), params.index_rate, k=8))
        feats_i = F.interpolate(feats.unsqueeze(0).permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)[0]
        if feats0 is not None:
            feats0_i = F.interpolate(feats0.unsqueeze(0).permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)[0]
        else:
            feats0_i = None
        p_len = audio_seg.shape[0] // WINDOW
        p_len = min(p_len, feats_i.shape[0])
        if coarse is not None:
            p_len = min(p_len, len(coarse))
        if fine is not None:
            p_len = min(p_len, len(fine))
        if p_len <= 0:
            return np.zeros(0, dtype=np.float32)
        feats_i = feats_i[:p_len]
        if feats0_i is not None and model.f0:
            c = torch.from_numpy(coarse[:p_len].astype(np.int64)).unsqueeze(0)
            f = torch.from_numpy(fine[:p_len].astype(np.float32)).unsqueeze(0)
            pitchff = f.clone()
            pitchff[f > 0] = 1
            pitchff[f < 1] = params.protect
            feats_i = feats_i * pitchff[0].unsqueeze(-1) + feats0_i[:p_len] * (1 - pitchff[0].unsqueeze(-1))
        audio1 = model.infer_onnx(
            feats_i.numpy().astype(np.float32),
            p_len,
            coarse[:p_len] if model.f0 and coarse is not None else None,
            fine[:p_len] if model.f0 and fine is not None else None,
            sid_value,
        )
        return audio1

    def _infer_segment(
        self,
        model: LoadedModel,
        audio_seg: np.ndarray,
        coarse: np.ndarray | None,
        fine: np.ndarray | None,
        params: ConvertParams,
        index_obj: Any = None,
        sid_value: int = 0,
        formant_factor: float = 1.0,
    ) -> np.ndarray:
        if model.kind == "onnx":
            return self._infer_segment_onnx(model, audio_seg, coarse, fine, params, index_obj, sid_value)
        return self._infer_segment_pth(
            model,
            model.net_g,
            audio_seg,
            coarse if coarse is not None else np.zeros(len(audio_seg) // WINDOW, dtype=np.int64),
            fine if fine is not None else np.zeros(len(audio_seg) // WINDOW, dtype=np.float32),
            params,
            index_obj,
            sid_value,
            formant_factor,
        )

    # --------------------------------------------------------------- conversion
    def convert(
        self,
        audio: np.ndarray,
        params: ConvertParams,
        *,
        audio_sr: int = 16000,
        progress_cb: Callable[[float, str], None] | None = None,
        pad_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Convert mono float32 audio to the target voice.

        Returns a dict with ``audio`` (float32, range [-1, 1]), ``sr`` and metrics.
        ``pad_seconds`` overrides the context padding (use 0 for low-latency blocks).
        """
        params = params.normalized()
        t_start = time.perf_counter()
        model = self.get_model(params.model_path)
        sid_value = self._speaker_id(model, params.speaker_id)

        x = np.asarray(audio, dtype=np.float32)
        if x.ndim == 2:
            x = x.mean(axis=0)
        x = x.reshape(-1)
        if x.size == 0:
            raise ValueError("Audio d'entrée vide")
        if audio_sr != SR:
            x = resample_audio(x, audio_sr, SR)
        if x.size < 1600:
            raise ValueError("Audio trop court (minimum ~0.1 seconde)")
        peak = float(np.max(np.abs(x)))
        if peak > 1.0:
            x = x / (peak / 0.95)

        index_obj = None
        if params.index_rate > 0 and params.index_path and Path(params.index_path).is_file():
            try:
                index_obj = load_index(params.index_path)
            except Exception:
                logger.warning("Chargement d'index impossible:\n%s", traceback.format_exc())
                index_obj = None

        if progress_cb:
            progress_cb(0.05, f"Modèle chargé ({model.version}, {model.sr} Hz). Extraction des caractéristiques…")

        with self._convert_lock, torch.inference_mode():
            if params.seed is not None:
                _seed_everything(int(params.seed))
            t0 = time.perf_counter()
            # Pre-emphasis / DC removal identical to the reference RVC pipeline.
            audio = signal.filtfilt(self._bh, self._ah, x).astype(np.float32)

            formant = float(params.formant)
            formant_factor = 2.0 ** (formant / 12.0) if abs(formant) > 1e-6 else 1.0
            pad_sec = float(self.x_pad if pad_seconds is None else max(0.0, pad_seconds))
            t_pad = int(SR * pad_sec)
            t_pad_tgt = int(model.sr * pad_sec)
            t_pad2 = 2 * t_pad
            t_query = int(SR * self.x_query)
            t_center = int(SR * self.x_center)
            t_max = int(SR * self.x_max)

            # Decide where to split long audio: at the quietest point around each centre.
            audio_pad_for_min = np.pad(audio, (WINDOW // 2, WINDOW // 2), mode="reflect")
            opt_ts: list[int] = []
            if audio_pad_for_min.shape[0] > t_max:
                audio_sum = np.zeros_like(audio)
                for i in range(WINDOW):
                    segment = audio_pad_for_min[i : i - WINDOW]
                    n = min(len(audio_sum), len(segment))
                    audio_sum[:n] += np.abs(segment[:n])
                for t in range(t_center, audio.shape[0], t_center):
                    lo = max(0, t - t_query)
                    hi = min(len(audio_sum), t + t_query)
                    if hi <= lo:
                        continue
                    opt_ts.append(int(lo + np.argmin(audio_sum[lo:hi])))

            audio_pad = np.pad(audio, (t_pad, t_pad), mode="reflect") if t_pad > 0 else audio
            p_len = audio_pad.shape[0] // WINDOW

            t1 = time.perf_counter()
            coarse_full: np.ndarray | None = None
            fine_full: np.ndarray | None = None
            if model.f0:
                f0_method = params.f0_method
                # RMVPE/YIN run at 16 kHz; FCPE/CREPE use the selected torch device.
                f0_raw = f0_mod.extract_f0_hz(audio_pad, f0_method, device=self.device, is_half=self.is_half, pitch_shift=0.0)
                f0_raw = _fit_length(f0_raw, p_len)
                if params.filter_radius > 0 and f0_method in ("harvest", "pm", "crepe"):
                    f0_raw = _median_filter_f0(f0_raw, params.filter_radius)
                coarse_full, fine_full = f0_mod.postprocess_f0(f0_raw, pitch_shift=float(params.pitch) - formant)
                coarse_full = _fit_length(coarse_full, p_len, pad_value=1, dtype=np.int64)
                fine_full = _fit_length(fine_full, p_len, dtype=np.float32)
            t2 = time.perf_counter()

            feature_time = 0.0
            synth_time = 0.0
            audio_opt: list[np.ndarray] = []
            s = 0
            t_prev: int | None = None
            points = opt_ts + [None]
            total_points = len(points)

            for point_idx, t in enumerate(points):
                if t is None:
                    end = len(audio_pad)
                else:
                    t = int(t // WINDOW * WINDOW)
                    end = t + t_pad2 + WINDOW
                seg = audio_pad[s:end]
                if len(seg) > 2 * WINDOW:
                    a0 = time.perf_counter()
                    if coarse_full is not None:
                        c_seg = coarse_full[s // WINDOW : end // WINDOW]
                        f_seg = fine_full[s // WINDOW : end // WINDOW]
                    else:
                        c_seg, f_seg = None, None
                    out_seg = self._infer_segment(
                        model,
                        seg,
                        c_seg,
                        f_seg,
                        params,
                        index_obj=index_obj,
                        sid_value=sid_value,
                        formant_factor=formant_factor,
                    )
                    synth_time += time.perf_counter() - a0
                    trim = t_pad_tgt
                    if trim > 0 and len(out_seg) > 2 * trim:
                        out_seg = out_seg[trim:-trim]
                    elif trim > 0:
                        out_seg = out_seg[: max(0, len(out_seg) - trim)]
                    if out_seg.size:
                        audio_opt.append(out_seg)
                s = t if t is not None else s
                t_prev = t
                if progress_cb:
                    progress_cb(0.1 + 0.8 * (point_idx + 1) / total_points, f"Synthèse {point_idx + 1}/{total_points}…")

            if not audio_opt:
                raise RuntimeError("La synthèse n'a produit aucun échantillon audio")
            audio_out = np.concatenate(audio_opt).astype(np.float32)

            # Match expected duration (RVC rounds to 10 ms frames, padding adds tail samples).
            expected = int(round(len(x) / SR * model.sr))
            if abs(len(audio_out) - expected) > 0:
                audio_out = _fit_duration(audio_out, expected)

            if params.rms_mix_rate != 1.0:
                audio_out = _change_rms(x, SR, audio_out, model.sr, params.rms_mix_rate)

            out_sr = model.sr
            if params.resample_sr >= 16000 and params.resample_sr != model.sr:
                audio_out = resample_audio(audio_out, model.sr, params.resample_sr)
                out_sr = params.resample_sr

            peak_out = float(np.max(np.abs(audio_out))) if audio_out.size else 0.0
            limit = peak_out / 0.99
            if limit > 1.0:
                audio_out = audio_out / limit
            audio_out = np.clip(audio_out, -1.0, 1.0).astype(np.float32)

        total_time = time.perf_counter() - t_start
        metrics = {
            "feature_time": round(feature_time, 4),
            "f0_time": round(t2 - t1, 4),
            "synth_time": round(synth_time, 4),
            "total_time": round(total_time, 4),
            "audio_duration": round(len(x) / SR, 3),
            "output_duration": round(len(audio_out) / out_sr, 3),
            "rtf": round(total_time / max(len(x) / SR, 1e-6), 3),
            "device": str(self.device),
            "model_kind": model.kind,
            "model_version": model.version,
            "model_sr": model.sr,
            "index_used": bool(index_obj is not None and params.index_rate > 0),
            "f0_method": params.f0_method if model.f0 else "none",
            "speaker_id": sid_value,
        }
        if progress_cb:
            progress_cb(1.0, "Conversion terminée")
        return {"audio": audio_out, "sr": out_sr, "metrics": metrics, "params": asdict(params)}


# --------------------------------------------------------------------- utilities
def _resample_to_length(audio: np.ndarray, target_len: int) -> np.ndarray:
    if target_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if len(audio) == target_len:
        return audio.astype(np.float32, copy=False)
    if len(audio) == 0:
        return np.zeros(target_len, dtype=np.float32)
    try:
        out = resample_audio(audio.astype(np.float32), len(audio), target_len)
    except Exception:
        out = np.interp(
            np.linspace(0, max(len(audio) - 1, 0), target_len),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    return _fit_duration(out, target_len)


def _fit_duration(audio: np.ndarray, target_len: int) -> np.ndarray:
    if len(audio) == target_len:
        return audio
    if len(audio) > target_len:
        return audio[:target_len]
    return np.pad(audio, (0, target_len - len(audio)), mode="constant")


def _fit_length(arr: np.ndarray, length: int, pad_value: float | int = 0, dtype=np.float32) -> np.ndarray:
    arr = np.asarray(arr)
    if len(arr) == length:
        return arr.astype(dtype, copy=False)
    if len(arr) > length:
        return arr[:length].astype(dtype, copy=False)
    return np.pad(arr, (0, length - len(arr)), mode="constant", constant_values=pad_value).astype(dtype, copy=False)


def _median_filter_f0(f0: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or f0.size == 0:
        return f0
    out = f0.copy()
    voiced = f0 > 0
    if not voiced.any():
        return out
    # Only smooth voiced frames; leave unvoiced markers for postprocess_f0 to interpolate.
    for i in np.where(voiced)[0]:
        lo, hi = max(0, i - radius), min(len(f0), i + radius + 1)
        vals = f0[lo:hi]
        vals = vals[vals > 0]
        if vals.size:
            out[i] = float(np.median(vals))
    return out


def _change_rms(data1: np.ndarray, sr1: int, data2: np.ndarray, sr2: int, rate: float) -> np.ndarray:
    """RVC RMS envelope mixing (rate 1 = keep converted loudness, 0 = input envelope)."""
    import librosa

    rms1 = librosa.feature.rms(y=data1, frame_length=sr1 // 2 * 2, hop_length=sr1 // 2)[0]
    rms2 = librosa.feature.rms(y=data2, frame_length=sr2 // 2 * 2, hop_length=sr2 // 2)[0]
    rms1_t = torch.from_numpy(rms1).float().unsqueeze(0).unsqueeze(0)
    rms2_t = torch.from_numpy(rms2).float().unsqueeze(0).unsqueeze(0)
    rms1_t = F.interpolate(rms1_t, size=len(data2), mode="linear", align_corners=False).squeeze()
    rms2_t = F.interpolate(rms2_t, size=len(data2), mode="linear", align_corners=False).squeeze()
    rms2_t = torch.clamp(rms2_t, min=1e-6)
    gain = torch.pow(rms1_t, 1.0 - rate) * torch.pow(rms2_t, rate - 1.0)
    return (data2 * gain.numpy()).astype(np.float32)


def _seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_ENGINES: dict[str, RVCInferenceEngine] = {}
_ENGINES_LOCK = threading.Lock()


def get_engine(tag: str = "main") -> RVCInferenceEngine:
    with _ENGINES_LOCK:
        engine = _ENGINES.get(tag)
        if engine is None:
            engine = RVCInferenceEngine(tag)
            _ENGINES[tag] = engine
        return engine


def reset_engines(preferred: str | None = None) -> None:
    with _ENGINES_LOCK:
        for engine in _ENGINES.values():
            engine.reconfigure(preferred)
