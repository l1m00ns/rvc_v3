"""Checkpoint inspection, conversion, merging and small-model extraction."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch

from .configs import (
    checkpoint_list_to_config,
    config_to_checkpoint_list,
    get_config_template,
)
from .models import (
    SYNTHESIZER_CLASSES,
    build_synthesizer,
)

logger = logging.getLogger(__name__)


def normalize_speaker_info(speaker_info: Any, n_spk: int | None = None) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[int] = set()
    if isinstance(speaker_info, dict):
        speaker_info = [{"id": k, "name": v} for k, v in speaker_info.items()]
    for item in speaker_info or []:
        try:
            sid = int(item["id"])
            name = str(item["name"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if sid < 0 or not name or sid in seen:
            continue
        if n_spk is not None and sid >= n_spk:
            continue
        if sid > 10000:
            continue
        seen.add(sid)
        result.append({"id": sid, "name": name})
    result.sort(key=lambda x: x["id"])
    return result


def _torch_load(path: str | Path) -> Any:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # older torch versions
        return torch.load(str(path), map_location="cpu")


def _strip_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for key, value in state.items():
        new_key = key
        if new_key.startswith("module."):
            new_key = new_key[len("module.") :]
        out[new_key] = value
    return out


def extract_generator_state(ckpt: dict[str, Any], drop_enc_q: bool = True) -> dict[str, torch.Tensor]:
    state = ckpt.get("weight")
    if state is None:
        state = ckpt.get("model")
    if state is None:
        raise ValueError("Le fichier ne contient ni 'weight' ni 'model'")
    if not isinstance(state, dict):
        raise ValueError("Format de poids invalide")
    out: dict[str, torch.Tensor] = {}
    for key, value in _strip_prefix(state).items():
        if drop_enc_q and "enc_q" in key:
            continue
        if isinstance(value, torch.Tensor):
            out[key] = value
    return out


def _infer_version_from_state(state: dict[str, torch.Tensor], default: str = "v2") -> str:
    emb = state.get("enc_p.emb_phone.weight")
    if emb is not None and emb.ndim == 2:
        return "v1" if int(emb.shape[1]) == 256 else "v2"
    return default


def _infer_sr_from_config(config: list[Any] | None) -> int | None:
    if config and isinstance(config, list) and len(config) >= 18:
        try:
            return int(config[17])
        except (TypeError, ValueError):
            return None
    return None


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read metadata from an RVC .pth checkpoint without loading the model."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Modèle introuvable: {path}")
    ckpt = _torch_load(path)
    if not isinstance(ckpt, dict):
        raise ValueError("Checkpoint RVC invalide")
    state = extract_generator_state(ckpt, drop_enc_q=False)
    emb = state.get("emb_g.weight")
    n_spk = int(emb.shape[0]) if emb is not None and emb.ndim == 2 else 0
    config = ckpt.get("config")
    if isinstance(config, list) and n_spk and len(config) >= 16:
        config = list(config)
        config[-3] = n_spk
    version = ckpt.get("version")
    if version not in ("v1", "v2"):
        version = _infer_version_from_state(state, "v2")
    if version == "v1":
        version = "v1"
    if "enc_p.emb_pitch.weight" in state:
        f0 = 1
    elif "enc_p.emb_pitch.weight" not in state and "enc_p.emb_phone.weight" in state:
        f0 = int(ckpt.get("f0", 0))
        if f0 not in (0, 1):
            f0 = 0
    else:
        f0 = int(ckpt.get("f0", 1) or 0)
    sr = ckpt.get("sr")
    if sr is None:
        sr = _infer_sr_from_config(config)
    if isinstance(sr, str):
        sr_int = {"32k": 32000, "40k": 40000, "48k": 48000}.get(sr, sr)
        sr = sr_int
    try:
        sr = int(sr) if sr is not None else 0
    except (TypeError, ValueError):
        sr = 0
    if not sr:
        ups = config[12] if isinstance(config, list) and len(config) > 12 else None
        if isinstance(ups, (list, tuple)) and ups:
            prod = 1
            for u in ups:
                prod *= int(u)
            sr = prod * 100
    speakers = normalize_speaker_info(ckpt.get("speaker_info"), n_spk or None)
    if not speakers and n_spk:
        speakers = [{"id": i, "name": f"Speaker {i}"} for i in range(n_spk)]
    emb_channels = 0
    emb_w = state.get("enc_p.emb_phone.weight")
    if emb_w is not None and emb_w.ndim == 2:
        emb_channels = int(emb_w.shape[1])
    training_only = "config" not in ckpt and "model" in ckpt
    return {
        "kind": "pth",
        "format": "pth",
        "training_checkpoint": training_only,
        "version": version,
        "f0": int(bool(f0)),
        "sr": sr,
        "sample_rate": sr,
        "n_spk": n_spk,
        "speakers": speakers,
        "info": str(ckpt.get("info", "Checkpoint d'entraînement" if training_only else "")),
        "emb_channels": emb_channels,
        "has_config": isinstance(config, list) and len(config) >= 18,
        "has_index_hint": bool(ckpt.get("index_rate")),
        "size_bytes": path.stat().st_size,
    }


def inspect_onnx(path: str | Path) -> dict[str, Any]:
    import onnxruntime as ort

    path = Path(path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta_raw = session.get_modelmeta().custom_metadata_map or {}
    metadata: dict[str, Any] = {}
    if "metadata" in meta_raw:
        try:
            metadata = json.loads(meta_raw["metadata"])
        except Exception:
            metadata = {}
    inputs = [{"name": i.name, "shape": i.shape, "type": i.type} for i in session.get_inputs()]
    input_map = {i["name"]: i for i in inputs}
    emb_channels = int(metadata.get("embChannels") or (768 if "v2" in str(metadata.get("version", "")) else 256))
    if "feats" in input_map:
        shape = input_map["feats"]["shape"]
        if len(shape) >= 3 and isinstance(shape[2], int):
            emb_channels = int(shape[2])
    version = str(metadata.get("version", "2"))
    if version.startswith("1"):
        rvc_version = "v1"
    else:
        rvc_version = "v2"
    if emb_channels == 256:
        rvc_version = "v1"
    elif emb_channels == 768:
        rvc_version = "v2"
    f0 = 1 if ("pitchf" in input_map or "pitch" in input_map or "nsff0" in input_map) else int(metadata.get("f0", 0) or 0)
    sr = int(metadata.get("samplingRate") or 48000)
    return {
        "kind": "onnx",
        "format": "onnx",
        "version": rvc_version,
        "raw_version": version,
        "f0": int(bool(f0)),
        "sr": sr,
        "sample_rate": sr,
        "n_spk": 1,
        "speakers": [{"id": 0, "name": "Speaker 0"}],
        "info": str(metadata.get("info", "Modèle ONNX RVC")),
        "emb_channels": emb_channels,
        "metadata": metadata,
        "inputs": inputs,
        "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in session.get_outputs()],
        "size_bytes": path.stat().st_size,
    }


def inspect_model_file(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() == ".onnx":
        return inspect_onnx(path)
    return inspect_checkpoint(path)


def load_synthesizer_from_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    is_half: bool = False,
    keep_enc_q: bool = False,
    remove_weight_norm: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a .pth checkpoint into a ready-to-run synthesizer module."""
    ckpt = _torch_load(path)
    meta = inspect_checkpoint(path)
    config = ckpt.get("config")
    if not isinstance(config, list) or len(config) < 18:
        raise ValueError(
            "Ce checkpoint n'est pas un modèle RVC autonome (config absente). "
            "Utilisez l'outil « Extraire un petit modèle »."
        )
    config = list(config)
    n_spk = int(meta.get("n_spk") or config[15])
    config[-3] = n_spk
    version = meta["version"]
    f0 = int(meta["f0"])
    key = (version, f0)
    if key not in SYNTHESIZER_CLASSES:
        raise ValueError(f"Architecture non prise en charge: {key}")
    cls = SYNTHESIZER_CLASSES[key]
    net = cls(*config, is_half=False)
    state = extract_generator_state(ckpt, drop_enc_q=not keep_enc_q)
    if not keep_enc_q and hasattr(net, "enc_q"):
        del net.enc_q
    missing, unexpected = net.load_state_dict(state, strict=False)
    real_missing = [k for k in missing if "enc_q" not in k and (keep_enc_q or k != "enc_q")]
    if real_missing:
        # A few third-party checkpoints omit unused modules. Only fail when a
        # meaningful part of the network is absent.
        core_missing = [k for k in real_missing if k.startswith(("enc_p.", "dec.", "flow.", "emb_g."))]
        if core_missing:
            raise ValueError(
                "Poids incompatibles avec l'architecture RVC attendue. Clés manquantes: "
                + ", ".join(core_missing[:6])
            )
        logger.warning("Checkpoint incomplet (clés ignorées): %s", real_missing[:8])
    if unexpected:
        logger.debug("Clés inattendues ignorées: %s", unexpected[:8])
    net = net.to(device)
    net = net.half() if is_half else net.float()
    net.eval()
    if remove_weight_norm:
        try:
            net.remove_weight_norm()
        except Exception:
            logger.debug("remove_weight_norm a échoué", exc_info=True)
    return net, meta


def renormalize_emb_g_shape(ckpt_config_list: list[Any], n_spk: int) -> list[Any]:
    cfg = list(ckpt_config_list)
    if len(cfg) >= 16:
        cfg[-3] = int(n_spk)
    return cfg


def build_small_checkpoint(
    state: dict[str, torch.Tensor],
    config_list: list[Any],
    *,
    version: str,
    sr: int,
    f0: int,
    info: str = "",
    speakers: list[dict[str, Any]] | None = None,
    half: bool = True,
) -> OrderedDict:
    state = _strip_prefix(state)
    out = OrderedDict()
    out["weight"] = OrderedDict()
    for key, value in state.items():
        if "enc_q" in key:
            continue
        if not isinstance(value, torch.Tensor):
            continue
        out["weight"][key] = value.detach().cpu().half() if half else value.detach().cpu().float()
    n_spk = int(config_list[15])
    out["config"] = list(config_list)
    out["info"] = info or ""
    out["sr"] = int(sr)
    out["f0"] = int(bool(f0))
    out["version"] = version
    speakers = normalize_speaker_info(speakers, n_spk)
    if speakers:
        out["speaker_info"] = speakers
    return out


def save_small_checkpoint(
    state: dict[str, torch.Tensor],
    config_list: list[Any],
    output_path: str | Path,
    *,
    version: str,
    sr: int,
    f0: int,
    info: str = "",
    speakers: list[dict[str, Any]] | None = None,
    half: bool = True,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_small_checkpoint(
        state,
        config_list,
        version=version,
        sr=sr,
        f0=f0,
        info=info,
        speakers=speakers,
        half=half,
    )
    torch.save(payload, str(output_path))
    return output_path


def save_training_model(
    net_g: torch.nn.Module,
    config: dict[str, Any],
    output_path: str | Path,
    *,
    info: str = "",
    speakers: list[dict[str, Any]] | None = None,
    epoch: int | None = None,
) -> Path:
    state = net_g.state_dict()
    n_spk = int(config.get("n_spk", 1))
    cfg_list = config_to_checkpoint_list(config, n_spk=n_spk)
    text = info or (f"{config.get('version', 'v2')} {config.get('sr')} Hz · {n_spk} locuteur(s)")
    if epoch is not None:
        text = f"epoch {epoch} · {text}"
    return save_small_checkpoint(
        state,
        cfg_list,
        output_path,
        version=config.get("version", "v2"),
        sr=int(config.get("sr", config["data"]["sampling_rate"])),
        f0=int(config.get("f0", 1)),
        info=text,
        speakers=speakers,
        half=True,
    )


def extract_small_model(
    source_path: str | Path,
    output_path: str | Path,
    *,
    name: str = "",
    sr: int | None = None,
    version: str | None = None,
    f0: int | None = None,
    info: str = "",
    speaker_info: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract a compact inference .pth from any training or full checkpoint."""
    source_path = Path(source_path)
    ckpt = _torch_load(source_path)
    if not isinstance(ckpt, dict):
        raise ValueError("Checkpoint invalide")
    if "weight" in ckpt and "config" in ckpt and isinstance(ckpt["config"], list):
        # Already an inference checkpoint: copy weights/config with refreshed metadata.
        config = list(ckpt["config"])
        meta = inspect_checkpoint(source_path)
        state = extract_generator_state(ckpt, drop_enc_q=True)
        sr_val = int(sr or meta.get("sr") or config[-1])
        version_val = version or meta["version"]
        f0_val = int(f0 if f0 is not None else meta["f0"])
        speakers = speaker_info if speaker_info is not None else meta.get("speakers", [])
        info_val = info if info else meta.get("info", "")
        return {
            "path": str(
                save_small_checkpoint(
                    state, config, output_path, version=version_val, sr=sr_val, f0=f0_val, info=info_val, speakers=speakers
                )
            ),
            "version": version_val,
            "sr": sr_val,
            "f0": f0_val,
        }

    state = extract_generator_state(ckpt, drop_enc_q=True)
    state_meta = _infer_state_metadata(state)
    ckpt_meta = ckpt.get("metadata", {}) if isinstance(ckpt.get("metadata"), dict) else {}
    config_json = None
    for candidate in (source_path.parent / "config.json", source_path.parent / "args.json"):
        if candidate.is_file():
            try:
                config_json = json.loads(candidate.read_text(encoding="utf-8"))
                break
            except Exception:
                pass
    sr_val = int(sr or ckpt.get("sr") or config_json_value(config_json, "sampling_rate") or 48000)
    version_val = version or ckpt.get("version") or state_meta.get("version") or "v2"
    if version_val not in ("v1", "v2"):
        version_val = "v2"
    if f0 is not None:
        f0_val = int(bool(f0))
    elif "f0" in ckpt:
        f0_val = int(bool(ckpt["f0"]))
    elif ckpt_meta.get("f0") is not None:
        f0_val = int(bool(ckpt_meta["f0"]))
    else:
        f0_val = int("enc_p.emb_pitch.weight" in state or state_meta.get("f0", 1))
    n_spk = int(state_meta.get("n_spk") or 1)
    # Architecture parameters must match the trained state dict.
    base = get_config_template(version_val, sr_val, f0_val, n_spk)
    inferred = _infer_architecture_from_state(state)
    base["model"].update(inferred)
    base["model"]["spk_embed_dim"] = n_spk
    base["n_spk"] = n_spk
    config_list = config_to_checkpoint_list(base, n_spk=n_spk)
    speakers = speaker_info
    if speakers is None:
        speakers = normalize_speaker_info((config_json or {}).get("speaker_info"), n_spk)
        if not speakers:
            speakers = normalize_speaker_info(ckpt.get("speaker_info"), n_spk)
        if not speakers:
            speakers = [{"id": i, "name": f"Speaker {i}"} for i in range(n_spk)]
    info_val = info or f"Extrait de {source_path.name} ({version_val}, {sr_val} Hz)"
    saved = save_small_checkpoint(
        state,
        config_list,
        output_path,
        version=version_val,
        sr=sr_val,
        f0=f0_val,
        info=info_val,
        speakers=speakers,
    )
    return {"path": str(saved), "version": version_val, "sr": sr_val, "f0": f0_val, "n_spk": n_spk}


def config_json_value(config_json: Any, key: str) -> Any:
    if not isinstance(config_json, dict):
        return None
    if key in config_json:
        return config_json[key]
    data = config_json.get("data")
    if isinstance(data, dict) and key in data:
        return data[key]
    return None


def _infer_state_metadata(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    emb = state.get("enc_p.emb_phone.weight")
    if emb is not None and emb.ndim == 2:
        out["version"] = "v1" if int(emb.shape[1]) == 256 else "v2"
    emb_g = state.get("emb_g.weight")
    if emb_g is not None and emb_g.ndim == 2:
        out["n_spk"] = int(emb_g.shape[0])
    out["f0"] = 1 if "enc_p.emb_pitch.weight" in state else 0
    return out


def _infer_architecture_from_state(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Infer architecture hyper-parameters from the trained weights."""
    inferred: dict[str, Any] = {}
    emb = state.get("enc_p.emb_phone.weight")
    if emb is not None and emb.ndim == 2:
        inferred["inter_channels"] = int(state["dec.conv_pre.weight"].shape[0]) if "dec.conv_pre.weight" in state else 192
        inferred["hidden_channels"] = int(emb.shape[0])
    # upsample rates from dec.ups.* weight_v shape (out_channels, in_channels, kernel)
    ups = []
    kernels = []
    idx = 0
    while f"dec.ups.{idx}.weight_v" in state:
        w = state[f"dec.ups.{idx}.weight_v"]
        k = int(w.shape[2])
        in_ch = int(w.shape[1])
        out_ch = int(w.shape[0])
        # rate = in_ch / out_ch
        rate = max(1, in_ch // out_ch)
        ups.append(rate)
        kernels.append(k)
        idx += 1
    if ups:
        inferred["upsample_rates"] = ups
        inferred["upsample_kernel_sizes"] = kernels
    if "dec.conv_pre.weight" in state:
        inferred["upsample_initial_channel"] = int(state["dec.conv_pre.weight"].shape[0])
    if "dec.cond.weight" in state:
        inferred["gin_channels"] = int(state["dec.cond.weight"].shape[1])
    return inferred


def merge_models(
    path1: str | Path,
    path2: str | Path,
    alpha1: float,
    output_path: str | Path,
    *,
    info: str = "",
    name: str = "",
    version: str | None = None,
    sr: int | None = None,
    f0: int | None = None,
    speaker_info: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Linearly interpolate two RVC models (alpha1 * model1 + (1-alpha1) * model2)."""
    if not (0.0 <= alpha1 <= 1.0):
        raise ValueError("alpha doit être compris entre 0 et 1")
    ckpt1 = _torch_load(path1)
    ckpt2 = _torch_load(path2)
    meta1 = inspect_checkpoint(path1)
    meta2 = inspect_checkpoint(path2)
    state1 = extract_generator_state(ckpt1, drop_enc_q=True)
    state2 = extract_generator_state(ckpt2, drop_enc_q=True)
    keys1, keys2 = sorted(state1.keys()), sorted(state2.keys())
    if keys1 != keys2:
        only1 = [k for k in keys1 if k not in state2][:5]
        only2 = [k for k in keys2 if k not in state1][:5]
        raise ValueError(
            "Fusion impossible: les deux modèles n'ont pas la même architecture "
            f"(clés différentes: {only1 + only2})"
        )
    for key in keys1:
        s1, s2 = state1[key].shape, state2[key].shape
        if key == "emb_g.weight" and s1 != s2:
            continue
        if s1 != s2:
            raise ValueError(f"Fusion impossible: forme différente pour {key} ({tuple(s1)} vs {tuple(s2)})")
    merged: dict[str, torch.Tensor] = {}
    for key in keys1:
        w1 = state1[key].float()
        w2 = state2[key].float()
        if key == "emb_g.weight" and w1.shape != w2.shape:
            rows = min(w1.shape[0], w2.shape[0])
            merged[key] = (alpha1 * w1[:rows] + (1 - alpha1) * w2[:rows]).half()
        else:
            merged[key] = (alpha1 * w1 + (1 - alpha1) * w2).half()
    config_list = list(ckpt1.get("config") or []) if isinstance(ckpt1.get("config"), list) else []
    if len(config_list) >= 18:
        config_list[-3] = int(merged["emb_g.weight"].shape[0])
    else:
        base_version = version or meta1["version"]
        base_sr = int(sr or meta1["sr"] or 48000)
        base = get_config_template(base_version, base_sr, int(f0 if f0 is not None else meta1["f0"]), int(merged["emb_g.weight"].shape[0]))
        base["model"].update(_infer_architecture_from_state(merged))
        config_list = config_to_checkpoint_list(base, n_spk=int(merged["emb_g.weight"].shape[0]))
    out_version = version or meta1["version"]
    out_sr = int(sr or meta1["sr"] or (int(config_list[17]) if len(config_list) >= 18 else 48000))
    out_f0 = int(f0 if f0 is not None else meta1["f0"])
    spk = speaker_info
    if spk is None:
        spk = meta1["speakers"] if meta1["speakers"] == meta2["speakers"] else None
    out_info = info or f"Fusion {int(alpha1 * 100)}% {Path(path1).stem} + {int((1 - alpha1) * 100)}% {Path(path2).stem}"
    saved = save_small_checkpoint(
        merged,
        config_list,
        output_path,
        version=out_version,
        sr=out_sr,
        f0=out_f0,
        info=out_info,
        speakers=spk,
    )
    return {"path": str(saved), "version": out_version, "sr": out_sr, "f0": out_f0, "n_spk": int(merged["emb_g.weight"].shape[0])}


def update_model_info(path: str | Path, info: str, speaker_info: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    path = Path(path)
    ckpt = _torch_load(path)
    if not isinstance(ckpt, dict) or "weight" not in ckpt:
        raise ValueError("Seuls les modèles RVC .pth autonomes peuvent être modifiés")
    ckpt["info"] = str(info)
    if speaker_info is not None:
        n_spk = int(ckpt["weight"]["emb_g.weight"].shape[0]) if "emb_g.weight" in ckpt["weight"] else None
        norm = normalize_speaker_info(speaker_info, n_spk)
        if norm:
            ckpt["speaker_info"] = norm
    torch.save(ckpt, str(path))
    return inspect_checkpoint(path)
