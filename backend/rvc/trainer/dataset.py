"""Dataset preparation, feature extraction and FAISS index building for RVC."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.io import wavfile

from backend.config import INDICES_DIR
from backend.core.audio import load_audio, resample_audio
from backend.core.errors import JobCancelled
from backend.rvc import f0 as f0_mod
from backend.rvc.hubert import get_hubert
from backend.core.experiments import (
    exp_dir_for,
    load_config,
    manifest_entries,
    read_experiment,
)

Logger = Callable[[str], None]
Progress = Callable[[float, str], None]
StopCheck = Callable[[], bool]


# --------------------------------------------------------------------- slicing
def get_rms(y: np.ndarray, frame_length: int = 2048, hop_length: int = 512, pad_mode: str = "constant") -> np.ndarray:
    padding = (int(frame_length // 2), int(frame_length // 2))
    y = np.pad(y, padding, mode=pad_mode)
    if y.shape[0] < frame_length:
        return np.zeros((1, 1), dtype=np.float32)
    n_frames = 1 + (y.shape[0] - frame_length) // hop_length
    strides = (y.strides[0] * hop_length, y.strides[0])
    frames = np.lib.stride_tricks.as_strided(y, shape=(n_frames, frame_length), strides=strides)
    return np.sqrt(np.mean(np.square(frames), axis=-1, keepdims=True)).T


class Slicer:
    """Energy-based silence splitter compatible with the RVC audio slicer."""

    def __init__(
        self,
        sr: int,
        threshold: float = -40.0,
        min_length: int = 5000,
        min_interval: int = 300,
        hop_size: int = 20,
        max_sil_kept: int = 5000,
    ):
        if not min_length >= min_interval >= hop_size:
            raise ValueError("Condition requise: min_length >= min_interval >= hop_size")
        if not max_sil_kept >= hop_size:
            raise ValueError("Condition requise: max_sil_kept >= hop_size")
        min_interval_seconds = sr * min_interval / 1000
        self.threshold = 10 ** (threshold / 20.0)
        self.hop_size = max(1, round(sr * hop_size / 1000))
        self.win_size = max(1, min(round(min_interval_seconds), 4 * self.hop_size))
        self.min_length = max(1, round(sr * min_length / 1000 / self.hop_size))
        self.min_interval = max(1, round(min_interval_seconds / self.hop_size))
        self.max_sil_kept = max(1, round(sr * max_sil_kept / 1000 / self.hop_size))

    def _apply_slice(self, waveform: np.ndarray, begin: int, end: int) -> np.ndarray:
        if waveform.ndim > 1:
            return waveform[:, begin * self.hop_size : min(waveform.shape[1], end * self.hop_size)]
        return waveform[begin * self.hop_size : min(waveform.shape[0], end * self.hop_size)]

    def slice(self, waveform: np.ndarray) -> list[np.ndarray]:
        samples = waveform.mean(axis=0) if waveform.ndim > 1 else waveform
        if samples.shape[0] <= self.min_length * self.hop_size:
            return [waveform]
        rms_list = get_rms(y=samples, frame_length=self.win_size, hop_length=self.hop_size).squeeze(0)
        sil_tags: list[tuple[int, int]] = []
        silence_start: int | None = None
        clip_start = 0
        for i, rms in enumerate(rms_list):
            if rms < self.threshold:
                if silence_start is None:
                    silence_start = i
                continue
            if silence_start is None:
                continue
            is_leading_silence = silence_start == 0 and i > self.max_sil_kept
            need_slice_middle = (i - silence_start >= self.min_interval) and (i - clip_start >= self.min_length)
            if not is_leading_silence and not need_slice_middle:
                silence_start = None
                continue
            if i - silence_start <= self.max_sil_kept:
                pos = int(rms_list[silence_start : i + 1].argmin()) + silence_start
                if silence_start == 0:
                    sil_tags.append((0, pos))
                else:
                    sil_tags.append((pos, pos))
                clip_start = pos
            elif i - silence_start <= self.max_sil_kept * 2:
                pos = int(rms_list[i - self.max_sil_kept : silence_start + self.max_sil_kept + 1].argmin())
                pos += i - self.max_sil_kept
                pos_l = int(rms_list[silence_start : silence_start + self.max_sil_kept + 1].argmin()) + silence_start
                pos_r = int(rms_list[i - self.max_sil_kept : i + 1].argmin()) + i - self.max_sil_kept
                if silence_start == 0:
                    sil_tags.append((0, pos_r))
                    clip_start = pos_r
                else:
                    sil_tags.append((min(pos_l, pos), max(pos_r, pos)))
                    clip_start = max(pos_r, pos)
            else:
                pos_l = int(rms_list[silence_start : silence_start + self.max_sil_kept + 1].argmin()) + silence_start
                pos_r = int(rms_list[i - self.max_sil_kept : i + 1].argmin()) + i - self.max_sil_kept
                if silence_start == 0:
                    sil_tags.append((0, pos_r))
                else:
                    sil_tags.append((pos_l, pos_r))
                clip_start = pos_r
            silence_start = None
        total_frames = rms_list.shape[0]
        if silence_start is not None and total_frames - silence_start >= self.min_interval:
            silence_end = min(total_frames, silence_start + self.max_sil_kept)
            pos = int(rms_list[silence_start : silence_end + 1].argmin()) + silence_start
            sil_tags.append((pos, total_frames + 1))
        if not sil_tags:
            return [waveform]
        chunks: list[np.ndarray] = []
        if sil_tags[0][0] > 0:
            chunks.append(self._apply_slice(waveform, 0, sil_tags[0][0]))
        for i in range(len(sil_tags) - 1):
            chunks.append(self._apply_slice(waveform, sil_tags[i][1], sil_tags[i + 1][0]))
        if sil_tags[-1][1] < total_frames:
            chunks.append(self._apply_slice(waveform, sil_tags[-1][1], total_frames))
        return chunks


# ------------------------------------------------------------------- helpers
def _make_logger(exp_dir: Path, log_filename: str, log: Logger | None) -> Logger:
    log_path = exp_dir / log_filename
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock_state = {"first": True}

    def _log(message: str) -> None:
        text = f"[{time.strftime('%H:%M:%S')}] {message}"
        if lock_state["first"]:
            mode = "w"
            lock_state["first"] = False
        else:
            mode = "a"
        try:
            with open(log_path, mode, encoding="utf-8") as handle:
                handle.write(text + "\n")
        except Exception:
            pass
        if log:
            try:
                log(text)
            except Exception:
                pass
        else:
            print(text, flush=True)

    return _log


def _safe_key(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return text[:48] or "clip"


def _read_manifest(exp_dir: Path) -> dict[str, Any]:
    path = exp_dir / "slices_manifest.json"
    if not path.is_file():
        raise RuntimeError("Aucune donnée prétraitée. Lancez l'étape « Prétraitement » d'abord.")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------- preprocessing
def preprocess_experiment(
    exp_id: str,
    *,
    options: dict[str, Any] | None = None,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    """Slice the raw dataset into normalized GT and 16 kHz clips."""
    exp_dir = exp_dir_for(exp_id)
    meta = read_experiment(exp_id)
    entries = manifest_entries(exp_id)
    if not entries:
        raise RuntimeError("Le jeu de données est vide. Importez des fichiers audio avant le prétraitement.")
    sr = int(meta["sr"])
    pp_cfg = dict(meta.get("preprocess") or {})
    if options:
        for key in ("per", "threshold", "min_length", "min_interval", "hop_size", "max_sil_kept"):
            if options.get(key) is not None:
                pp_cfg[key] = options[key]
    per = max(0.5, min(30.0, float(pp_cfg.get("per", 3.7))))
    overlap = min(0.3, per * 0.25)
    tail = per + overlap
    max_peak_gain = 0.9
    alpha = 0.75
    out_log = _make_logger(exp_dir, "preprocess.log", log)
    out_log(
        f"[数据切分][Début] {len(entries)} fichier(s) · {sr} Hz · segments de {per:.1f}s"
    )

    gt_dir = exp_dir / "0_gt_wavs"
    wav16_dir = exp_dir / "1_16k_wavs"
    for folder in (
        gt_dir,
        wav16_dir,
        exp_dir / "2a_f0",
        exp_dir / "2b-f0nsf",
        exp_dir / "3_feature256",
        exp_dir / "3_feature768",
    ):
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)
    for stale in exp_dir.glob("*.spec.pt"):
        try:
            stale.unlink()
        except OSError:
            pass

    slicer = Slicer(
        sr=sr,
        threshold=float(pp_cfg.get("threshold", -42)),
        min_length=int(pp_cfg.get("min_length", 1500)),
        min_interval=int(pp_cfg.get("min_interval", 400)),
        hop_size=int(pp_cfg.get("hop_size", 15)),
        max_sil_kept=int(pp_cfg.get("max_sil_kept", 500)),
    )
    bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=sr)
    slices: list[dict[str, Any]] = []
    failed = 0
    total_seconds = 0.0

    def write_segment(tmp_audio: np.ndarray, key: str, entry: dict[str, Any], seg_index: int) -> bool:
        nonlocal total_seconds
        tmp_max = float(np.max(np.abs(tmp_audio))) if tmp_audio.size else 0.0
        if not np.isfinite(tmp_max) or tmp_max <= 1e-4 or tmp_max > 2.5:
            return False
        tmp_audio = (tmp_audio / tmp_max * (max_peak_gain * alpha)) + (1 - alpha) * tmp_audio
        tmp_audio = tmp_audio.astype(np.float32)
        gt_path = gt_dir / f"{key}_{seg_index:03d}.wav"
        wav16_path = wav16_dir / f"{key}_{seg_index:03d}.wav"
        # float32 WAV via scipy matches the reference loader and avoids quantization.
        wavfile.write(str(gt_path), sr, tmp_audio)
        audio_16k = resample_audio(tmp_audio, sr, 16000).astype(np.float32)
        if audio_16k.size < 1600:
            gt_path.unlink(missing_ok=True)
            return False
        wavfile.write(str(wav16_path), 16000, audio_16k)
        duration = len(audio_16k) / 16000.0
        total_seconds += duration
        slices.append(
            {
                "key": f"{key}_{seg_index:03d}",
                "speaker_id": int(entry.get("speaker_id", 0)),
                "source_id": entry.get("id"),
                "source_filename": entry.get("original_name") or entry.get("filename"),
                "gt": gt_path.relative_to(exp_dir).as_posix(),
                "wav16": wav16_path.relative_to(exp_dir).as_posix(),
                "frames": len(audio_16k) // 160,
                "samples16k": len(audio_16k),
                "duration": round(duration, 3),
            }
        )
        return True

    for file_idx, entry in enumerate(entries):
        if should_stop and should_stop():
            raise JobCancelled()
        if progress:
            progress(file_idx / max(1, len(entries)), f"Prétraitement {file_idx + 1}/{len(entries)} · {entry.get('filename')}")
        path = exp_dir / entry["path"]
        try:
            audio = load_audio(str(path), sr=sr, mono=True)
            if audio.size == 0:
                raise ValueError("audio vide")
            audio = signal.lfilter(bh, ah, audio).astype(np.float32)
            chunks = slicer.slice(audio)
            key = _safe_key(str(entry.get("id", file_idx)))
            local_count = 0
            for chunk in chunks:
                if chunk is None or len(chunk) < int(0.1 * sr):
                    continue
                i = 0
                start = 0
                while True:
                    start = int(sr * (per - overlap) * i)
                    i += 1
                    if len(chunk[start:]) > tail * sr:
                        tmp_audio = chunk[start : start + int(per * sr)]
                        if write_segment(tmp_audio, key, entry, local_count):
                            local_count += 1
                    else:
                        tmp_audio = chunk[start:]
                        if len(tmp_audio) >= int(0.15 * sr):
                            if write_segment(tmp_audio, key, entry, local_count):
                                local_count += 1
                        break
                    if i > 10000:
                        break
            out_log(f"[数据切分] {entry.get('filename')} → {local_count} segment(s)")
        except Exception:
            failed += 1
            out_log(f"[数据切分][Échec] {entry.get('filename')}\n{traceback.format_exc()}")

    if not slices:
        raise RuntimeError("Aucun segment audio valide n'a été produit. Vérifiez les fichiers importés.")
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sampling_rate": sr,
        "per": per,
        "overlap": overlap,
        "slices": slices,
    }
    _write_json(exp_dir / "slices_manifest.json", manifest)
    summary = {
        "files": len(entries),
        "failed": failed,
        "slices": len(slices),
        "duration": round(total_seconds, 2),
    }
    _write_json(exp_dir / "preprocess_report.json", summary)
    out_log(f"[数据切分][Terminé] {len(slices)} segment(s) · {total_seconds:.1f}s · {failed} échec(s)")
    if progress:
        progress(1.0, f"Prétraitement terminé: {len(slices)} segments")
    return summary


# ------------------------------------------------------------------- F0 files
def extract_f0_files(
    exp_id: str,
    *,
    method: str = "harvest",
    device: str | None = None,
    is_half: bool = False,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    from backend.rvc.inference import get_engine

    exp_dir = exp_dir_for(exp_id)
    manifest = _read_manifest(exp_dir)
    slices = manifest["slices"]
    out_log = _make_logger(exp_dir, "extract.log", log)
    out_log(f"[F0] Extraction avec {method.upper()} sur {len(slices)} segment(s)")
    engine = get_engine()
    dev = device or str(engine.device)
    half = bool(is_half and dev.startswith("cuda"))
    f0_dir = exp_dir / "2a_f0"
    f0f_dir = exp_dir / "2b-f0nsf"
    f0_dir.mkdir(parents=True, exist_ok=True)
    f0f_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    failed = 0
    for i, item in enumerate(slices):
        if should_stop and should_stop():
            raise JobCancelled()
        key = item["key"]
        coarse_path = f0_dir / f"{key}.npy"
        fine_path = f0f_dir / f"{key}.npy"
        if coarse_path.is_file() and fine_path.is_file():
            done += 1
            continue
        try:
            wav_path = exp_dir / item["wav16"]
            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != 16000:
                audio = resample_audio(audio, sr, 16000)
            f0 = _extract_f0_fast(audio, method, dev, half)
            n_frames = max(1, len(audio) // 160)
            f0 = _fit_f0(f0, n_frames)
            coarse, fine = f0_mod.quantize_f0_for_dataset(f0)
            np.save(coarse_path, coarse.astype(np.int64))
            np.save(fine_path, fine.astype(np.float32))
            done += 1
        except Exception:
            failed += 1
            out_log(f"[F0][Échec] {key}\n{traceback.format_exc()}")
        if progress:
            progress((i + 1) / len(slices), f"F0 {i + 1}/{len(slices)} · {key}")
        if i % 25 == 0:
            out_log(f"[F0] Progression: {i + 1}/{len(slices)}")
    out_log(f"[F0] Terminé: {done} réussi(s), {failed} échec(s)")
    return {"count": done, "failed": failed, "method": method}


def _extract_f0_fast(audio: np.ndarray, method: str, device: str, is_half: bool) -> np.ndarray:
    return f0_mod.extract_f0_hz(audio, method, device=device, is_half=is_half, pitch_shift=0.0)


def _fit_f0(f0: np.ndarray, length: int) -> np.ndarray:
    f0 = np.asarray(f0, dtype=np.float32).reshape(-1)
    if f0.size == length:
        return f0
    if f0.size > length:
        return f0[:length]
    return np.pad(f0, (0, length - f0.size))


# ------------------------------------------------------------- HuBERT features
def extract_features(
    exp_id: str,
    *,
    version: str | None = None,
    device: str | None = None,
    is_half: bool = False,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    from backend.rvc.inference import get_engine

    exp_dir = exp_dir_for(exp_id)
    meta = read_experiment(exp_id)
    version = version or meta["version"]
    manifest = _read_manifest(exp_dir)
    slices = manifest["slices"]
    out_log = _make_logger(exp_dir, "extract.log", log)
    out_log(f"[HuBERT] Extraction {version} sur {len(slices)} segment(s)")
    engine = get_engine()
    dev = device or str(engine.device)
    half = bool(is_half and dev.startswith("cuda"))
    hubert = get_hubert(device=dev, is_half=half)
    out_dir = exp_dir / ("3_feature256" if version == "v1" else "3_feature768")
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    failed = 0
    for i, item in enumerate(slices):
        if should_stop and should_stop():
            raise JobCancelled()
        key = item["key"]
        out_path = out_dir / f"{key}.npy"
        if out_path.is_file():
            done += 1
            continue
        try:
            wav_path = exp_dir / item["wav16"]
            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != 16000:
                audio = resample_audio(audio, sr, 16000)
            feats = hubert.extract(audio, version)
            if feats.size == 0 or not np.isfinite(feats).all():
                raise ValueError("caractéristiques invalides (NaN ou vides)")
            np.save(out_path, feats.astype(np.float32))
            done += 1
        except Exception:
            failed += 1
            out_log(f"[HuBERT][Échec] {key}\n{traceback.format_exc()}")
        if progress:
            progress((i + 1) / len(slices), f"HuBERT {i + 1}/{len(slices)} · {key}")
        if i % 10 == 0:
            out_log(f"[HuBERT] Progression: {i + 1}/{len(slices)}")
    out_log(f"[HuBERT] Terminé: {done} réussi(s), {failed} échec(s)")
    return {"count": done, "failed": failed, "version": version, "dimension": 256 if version == "v1" else 768}


# --------------------------------------------------------------- index training
def train_index(
    exp_id: str,
    *,
    version: str | None = None,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    import faiss

    exp_dir = exp_dir_for(exp_id)
    meta = read_experiment(exp_id)
    version = version or meta["version"]
    manifest = _read_manifest(exp_dir)
    slices = manifest["slices"]
    feat_dir = exp_dir / ("3_feature256" if version == "v1" else "3_feature768")
    out_log = _make_logger(exp_dir, "index.log", log)
    if not feat_dir.is_dir():
        raise RuntimeError("Caractéristiques absentes. Lancez l'extraction des caractéristiques d'abord.")
    feature_paths = sorted(feat_dir.glob("*.npy"))
    if not feature_paths:
        raise RuntimeError("Aucune caractéristique trouvée. Lancez l'extraction d'abord.")
    by_key = {p.stem: p for p in feature_paths}
    groups: dict[int, list[Path]] = {}
    for item in slices:
        p = by_key.get(item["key"])
        if p is not None:
            groups.setdefault(int(item.get("speaker_id", 0)), []).append(p)
    if not groups:
        raise RuntimeError("Aucune caractéristique ne correspond aux segments du dataset.")
    INDICES_DIR.mkdir(parents=True, exist_ok=True)
    out_log(f"[Index] Construction pour {sum(len(v) for v in groups.values())} fichiers · {len(groups)} locuteur(s)")
    results = []
    multi = len(groups) > 1
    for speaker_id in sorted(groups):
        if should_stop and should_stop():
            raise JobCancelled()
        arrays = []
        for p in groups[speaker_id]:
            try:
                arr = np.load(p).astype(np.float32)
                if arr.ndim == 2 and arr.shape[0] > 0:
                    arrays.append(arr)
            except Exception:
                out_log(f"[Index][Avertissement] Fichier illisible: {p.name}")
        if not arrays:
            continue
        big = np.concatenate(arrays, axis=0)
        dim = int(big.shape[1])
        expected_dim = 256 if version == "v1" else 768
        if dim != expected_dim:
            raise RuntimeError(f"Dimension de caractéristiques inattendue: {dim} (attendu {expected_dim} pour {version})")
        rng = np.random.default_rng(1234)
        big = big[rng.permutation(big.shape[0])]
        suffix = f"_spk{speaker_id}" if multi else ""
        total_path = exp_dir / f"total_fea{suffix}.npy"
        np.save(total_path, big.astype(np.float32))
        n_vectors = big.shape[0]
        if n_vectors > 200000:
            try:
                from sklearn.cluster import MiniBatchKMeans

                out_log(f"[Index] Clustering de {n_vectors} vecteurs vers 10000 centres…")
                big = MiniBatchKMeans(
                    n_clusters=10000,
                    batch_size=256 * max(1, min(8, (os.cpu_count() or 4))),
                    compute_labels=False,
                    init="random",
                    verbose=False,
                ).fit(big).cluster_centers_.astype(np.float32)
            except Exception:
                out_log("[Index][Avertissement] Clustering impossible, utilisation des vecteurs bruts")
        n_vectors = big.shape[0]
        out_log(f"[Index] Locuteur {speaker_id}: forme={big.shape}, {n_vectors} vecteurs")
        use_ivf = n_vectors >= 64
        try:
            if use_ivf:
                n_ivf = max(1, min(int(16 * math.sqrt(n_vectors)), n_vectors // 39))
                index = faiss.index_factory(dim, f"IVF{n_ivf},Flat")
                ivf = faiss.extract_index_ivf(index)
                ivf.nprobe = 1
                trained_path = exp_dir / f"trained_IVF{n_ivf}_Flat_nprobe_1_{exp_id}_{version}{suffix}.index"
                index.train(big)
                faiss.write_index(index, str(trained_path))
                if progress:
                    progress(0.2, f"Index {speaker_id}: entraînement IVF terminé")
            else:
                n_ivf = 1
                index = faiss.IndexFlatIP(dim)
        except Exception:
            out_log(f"[Index][Avertissement] Index IVF impossible, utilisation d'un index plat\n{traceback.format_exc()}")
            use_ivf = False
            n_ivf = 1
            index = faiss.IndexFlatIP(dim)
        batch = 8192
        for start in range(0, n_vectors, batch):
            if should_stop and should_stop():
                raise JobCancelled()
            index.add(np.ascontiguousarray(big[start : start + batch]))
        if use_ivf:
            try:
                faiss.extract_index_ivf(index).nprobe = 1
            except Exception:
                pass
        added_name = f"added_IVF{n_ivf}_Flat_nprobe_1_{exp_id}_{version}{suffix}.index"
        added_path = exp_dir / added_name
        faiss.write_index(index, str(added_path))
        shared_path = INDICES_DIR / added_name
        shutil.copy2(added_path, shared_path)
        results.append(
            {
                "path": str(shared_path),
                "local_path": str(added_path),
                "filename": added_name,
                "speaker_id": speaker_id,
                "vectors": n_vectors,
                "dimension": dim,
                "ntotal": int(index.ntotal),
            }
        )
        out_log(f"[Index] Index construit: {added_name} ({index.ntotal} vecteurs)")
        if progress:
            progress(min(1.0, (len(results)) / max(1, len(groups))), f"Index {speaker_id} prêt ({index.ntotal} vecteurs)")
    if not results:
        raise RuntimeError("Aucun index n'a pu être construit.")
    _write_json(exp_dir / "index_report.json", {"indexes": results, "version": version})
    if progress:
        progress(1.0, f"{len(results)} index construit(s)")
    return {"indexes": results}
