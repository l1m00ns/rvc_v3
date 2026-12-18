"""Export RVC PyTorch checkpoints to the VCClient-compatible ONNX format (v2.1)."""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from backend.core.errors import JobCancelled
from backend.rvc.checkpoint import load_synthesizer_from_checkpoint, save_small_checkpoint

Logger = Callable[[str], None]
Progress = Callable[[float, str], None]
StopCheck = Callable[[], bool]


class _OnnxWrapperF0(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, feats: torch.Tensor, p_len: torch.Tensor, pitch: torch.Tensor, pitchf: torch.Tensor, sid: torch.Tensor) -> torch.Tensor:
        out, _mask, _ = self.net.infer(feats, p_len, pitch, pitchf, sid)
        return torch.clamp(out[0, 0], -1.0, 1.0)


class _OnnxWrapperNoF0(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, feats: torch.Tensor, p_len: torch.Tensor, sid: torch.Tensor) -> torch.Tensor:
        out, _mask, _ = self.net.infer(feats, p_len, sid)
        return torch.clamp(out[0, 0], -1.0, 1.0)


def export_onnx(
    model_path: str | Path,
    output_path: str | Path,
    *,
    opset: int = 17,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    """Export a VCClient/WebUI ``.pth`` model to ONNX (float32, metadata v2.1)."""
    import onnx

    model_path = Path(model_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    emit = log or (lambda m: print(m, flush=True))

    def step(frac: float, message: str) -> None:
        if progress:
            try:
                progress(frac, message)
            except Exception:
                pass

    if should_stop and should_stop():
        raise JobCancelled()
    emit(f"[ONNX] Chargement de {model_path.name}…")
    step(0.05, "Chargement du modèle")
    net, meta = load_synthesizer_from_checkpoint(model_path, device="cpu", is_half=False, keep_enc_q=False, remove_weight_norm=True)
    version = meta["version"]
    f0_flag = int(meta["f0"])
    sr = int(meta["sr"])
    emb_channels = 256 if version == "v1" else 768
    emit(f"[ONNX] Modèle {version} · {sr} Hz · F0={'oui' if f0_flag else 'non'} · {emb_channels} canaux")

    net.eval()
    # Replace stochastic latent sampling with deterministic zeros? Keep the
    # reference random sampling so exported timbre matches the PyTorch model.
    wrapper: nn.Module = _OnnxWrapperF0(net) if f0_flag else _OnnxWrapperNoF0(net)
    wrapper.eval()
    feats_len = 64
    feats = torch.randn(1, feats_len, emb_channels, dtype=torch.float32) * 0.1
    p_len = torch.LongTensor([feats_len])
    sid = torch.LongTensor([0])
    if f0_flag:
        pitch = torch.full((1, feats_len), 200, dtype=torch.int64)
        pitchf = torch.full((1, feats_len), 200.0, dtype=torch.float32)
        inputs = (feats, p_len, pitch, pitchf, sid)
        input_names = ["feats", "p_len", "pitch", "pitchf", "sid"]
        dynamic_axes = {"feats": {1: "feats_len"}, "pitch": {1: "feats_len"}, "pitchf": {1: "feats_len"}, "audio": {0: "audio_len"}}
    else:
        inputs = (feats, p_len, sid)
        input_names = ["feats", "p_len", "sid"]
        dynamic_axes = {"feats": {1: "feats_len"}, "audio": {0: "audio_len"}}

    temp_path = output_path.with_suffix(".exporting.onnx")
    if should_stop and should_stop():
        raise JobCancelled()
    emit("[ONNX] Export du graphe (cela peut prendre quelques minutes sur CPU)…")
    step(0.2, "Export du graphe ONNX")
    try:
        with torch.no_grad():
            try:
                torch.onnx.export(
                    wrapper,
                    inputs,
                    str(temp_path),
                    input_names=input_names,
                    output_names=["audio"],
                    dynamic_axes=dynamic_axes,
                    opset_version=opset,
                    do_constant_folding=False,
                    dynamo=False,
                )
            except TypeError:
                # Older/newer torch versions without the dynamo switch.
                torch.onnx.export(
                    wrapper,
                    inputs,
                    str(temp_path),
                    input_names=input_names,
                    output_names=["audio"],
                    dynamic_axes=dynamic_axes,
                    opset_version=opset,
                    do_constant_folding=False,
                )
        if should_stop and should_stop():
            temp_path.unlink(missing_ok=True)
            raise JobCancelled()
        emit("[ONNX] Ajout des métadonnées VCClient…")
        step(0.8, "Métadonnées VCClient")
        model = onnx.load(str(temp_path))
        metadata = {
            "application": "VC_CLIENT",
            "version": "2.1",
            "modelType": ("pyTorchRVCv2" if version == "v2" else "pyTorchRVC") + ("" if f0_flag else "Nono"),
            "samplingRate": sr,
            "f0": bool(f0_flag),
            "embChannels": emb_channels,
            "embedder": "hubert_base",
            "embOutputLayer": 12 if version == "v2" else 9,
            "useFinalProj": False if version == "v2" else True,
        }
        prop = model.metadata_props.add()
        prop.key = "metadata"
        prop.value = json.dumps(metadata)
        info = model.metadata_props.add()
        info.key = "info"
        info.value = str(meta.get("info") or model_path.stem)
        onnx.checker.check_model(model)
        onnx.save(model, str(output_path))
        temp_path.unlink(missing_ok=True)
    except JobCancelled:
        temp_path.unlink(missing_ok=True)
        raise
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    finally:
        try:
            wrapper.cpu()
            net.cpu()
        except Exception:
            pass
    size = output_path.stat().st_size
    emit(f"[ONNX] Terminé: {output_path.name} ({size / 1024 / 1024:.1f} Mo)")
    step(1.0, "Export ONNX terminé")
    return {
        "path": str(output_path),
        "filename": output_path.name,
        "size_bytes": size,
        "metadata": metadata,
        "opset": opset,
    }


def verify_onnx(onnx_path: str | Path, test_frames: int = 64) -> dict[str, Any]:
    """Run a real ONNX Runtime inference to validate the exported graph."""
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ins = {i.name: i for i in sess.get_inputs()}
    emb = 768 if "feats" in ins and sess.get_inputs()[0].shape[-1] in (768, "768") else 768
    meta_raw = None
    for prop in sess.get_modelmeta().custom_metadata_map.items():
        if prop[0] == "metadata":
            meta_raw = json.loads(prop[1])
    if meta_raw:
        emb = int(meta_raw.get("embChannels", 768))
    feeds: dict[str, np.ndarray] = {}
    for name, info in ins.items():
        lower = name.lower()
        dtype = info.type
        if lower in ("pitch", "pitch_coarse"):
            arr = np.full((1, test_frames), 200, dtype=np.int64)
        elif lower in ("pitchf", "nsff0", "pitch_fine"):
            arr = np.full((1, test_frames), 200.0, dtype=np.float32)
        elif lower in ("p_len", "lengths", "length"):
            arr = np.array([test_frames], dtype=np.int64)
        elif lower in ("sid", "speaker_id"):
            arr = np.array([0], dtype=np.int64)
        else:
            arr = np.random.default_rng(0).standard_normal((1, test_frames, emb)).astype(np.float32) * 0.1
        if dtype == "tensor(float16)":
            arr = arr.astype(np.float16)
        elif dtype == "tensor(float)":
            arr = arr.astype(np.float32)
        elif dtype == "tensor(int64)":
            arr = arr.astype(np.int64)
        feeds[name] = arr
    t0 = time.time()
    out = sess.run(None, feeds)[0]
    elapsed = time.time() - t0
    flat = np.asarray(out).reshape(-1)
    return {
        "ok": bool(flat.size > 0 and np.isfinite(flat).all()),
        "output_shape": list(np.asarray(out).shape),
        "samples": int(flat.size),
        "peak": float(np.max(np.abs(flat))) if flat.size else 0.0,
        "rms": float(np.sqrt(np.mean(flat.astype(np.float32) ** 2))) if flat.size else 0.0,
        "elapsed": round(elapsed, 3),
        "inputs": {k: v.type for k, v in ins.items()},
    }
