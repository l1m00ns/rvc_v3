"""Persistent training experiments: configuration, dataset manifest and status."""

from __future__ import annotations

import json
import re
import shutil
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import LOGS_DIR, ensure_dirs
from backend.core.audio import AUDIO_EXTENSIONS, AudioError, probe_audio

from ..rvc.configs import SUPPORTED_SAMPLE_RATES, get_config_template


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slugify_experiment(name: str) -> str:
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    text = re.sub(r"_+", "_", text)
    return text[:48] or f"exp_{int(time.time())}"


def exp_dir_for(exp_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", exp_id or ""):
        raise ValueError("Identifiant d'expérience invalide")
    return LOGS_DIR / exp_id


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def create_experiment(payload: dict[str, Any]) -> dict[str, Any]:
    ensure_dirs()
    raw_name = str(payload.get("name") or "").strip() or "Nouvelle voix"
    base_id = slugify_experiment(str(payload.get("id") or raw_name))
    exp_id = base_id
    counter = 2
    while (LOGS_DIR / exp_id).exists():
        exp_id = f"{base_id}_{counter}"
        counter += 1
    version = str(payload.get("version") or "v2").lower()
    if version not in ("v1", "v2"):
        raise ValueError("Version invalide (v1 ou v2)")
    sr = int(payload.get("sr") or 48000)
    if sr not in SUPPORTED_SAMPLE_RATES:
        raise ValueError("Taux d'échantillonnage invalide (32000, 40000 ou 48000)")
    if version == "v2" and sr not in (32000, 40000, 48000):
        raise ValueError("Taux invalide pour v2")
    f0 = 1 if payload.get("f0", True) else 0
    epochs = max(1, min(2000, int(payload.get("epochs") or (100 if version == "v2" else 200))))
    batch_size = max(1, min(32, int(payload.get("batch_size") or 4)))
    save_every = max(1, min(epochs, int(payload.get("save_every") or 5)))
    default_speaker = str(payload.get("speaker_name") or "Voix principale").strip() or "Voix principale"
    speakers = [{"id": 0, "name": default_speaker}]
    if isinstance(payload.get("speakers"), list) and payload["speakers"]:
        norm = []
        for i, item in enumerate(payload["speakers"]):
            name = str(item.get("name") if isinstance(item, dict) else item).strip()
            if name:
                norm.append({"id": len(norm), "name": name})
        if norm:
            speakers = norm
    pp = payload.get("preprocess") or {}
    preprocess = {
        "per": float(pp.get("per", 3.7)),
        "threshold": float(pp.get("threshold", -42)),
        "min_length": int(pp.get("min_length", 1500)),
        "min_interval": int(pp.get("min_interval", 400)),
        "hop_size": int(pp.get("hop_size", 15)),
        "max_sil_kept": int(pp.get("max_sil_kept", 500)),
    }
    exp_dir = LOGS_DIR / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "raw").mkdir(exist_ok=True)
    now = now_iso()
    meta = {
        "id": exp_id,
        "name": raw_name[:80],
        "created_at": now,
        "updated_at": now,
        "version": version,
        "sr": sr,
        "f0": f0,
        "epochs": epochs,
        "batch_size": batch_size,
        "save_every": save_every,
        "pretrain": bool(payload.get("pretrain", True)),
        "speakers": speakers,
        "preprocess": preprocess,
        "train": {
            "pretrain_g": payload.get("pretrain_g"),
            "pretrain_d": payload.get("pretrain_d"),
        },
    }
    config = get_config_template(version, sr, f0, len(speakers))
    config["train"]["epochs"] = epochs
    config["train"]["batch_size"] = batch_size
    config["speaker_info"] = speakers
    config["experiment"] = {"id": exp_id, "name": meta["name"], "preprocess": preprocess}
    _write_json(exp_dir / "experiment.json", meta)
    _write_json(exp_dir / "config.json", config)
    _write_json(exp_dir / "dataset_manifest.json", {"entries": [], "next_audio": 1})
    _write_json(exp_dir / "state.json", {"status": "created", "stages": {}})
    return meta


def read_experiment(exp_id: str) -> dict[str, Any]:
    exp_dir = exp_dir_for(exp_id)
    meta_path = exp_dir / "experiment.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Expérience introuvable: {exp_id}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def update_experiment(exp_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    meta = read_experiment(exp_id)
    exp_dir = exp_dir_for(exp_id)
    allowed = {"name", "epochs", "batch_size", "save_every", "pretrain", "speakers", "f0", "version", "sr"}
    for key, value in updates.items():
        if key not in allowed or value is None:
            continue
        if key == "name":
            meta["name"] = str(value).strip()[:80] or meta["name"]
        elif key == "epochs":
            meta["epochs"] = max(1, min(2000, int(value)))
        elif key == "batch_size":
            meta["batch_size"] = max(1, min(32, int(value)))
        elif key == "save_every":
            meta["save_every"] = max(1, min(meta["epochs"], int(value)))
        elif key == "pretrain":
            meta["pretrain"] = bool(value)
        elif key == "f0":
            val = int(bool(value))
            if val != int(meta.get("f0", 1)):
                raise ValueError("Le mode F0 ne peut pas être changé après création")
        elif key in ("version", "sr"):
            if key == "sr":
                val = int(value)
                if val not in SUPPORTED_SAMPLE_RATES:
                    raise ValueError("Taux d'échantillonnage invalide")
            else:
                val = str(value).lower()
                if val not in ("v1", "v2"):
                    raise ValueError("Version invalide")
            if val != meta.get(key):
                raise ValueError("La version et le taux d'échantillonnage ne peuvent pas être changés après création")
        elif key == "speakers":
            norm = []
            for i, item in enumerate(value or []):
                nm = str(item.get("name") if isinstance(item, dict) else item).strip()
                if nm:
                    norm.append({"id": len(norm), "name": nm})
            if norm and norm != meta.get("speakers"):
                if manifest_entries(exp_id):
                    raise ValueError("Impossible de renommer les locuteurs après import de fichiers")
                meta["speakers"] = norm
    meta["updated_at"] = now_iso()
    _write_json(exp_dir / "experiment.json", meta)
    config = get_config_template(meta["version"], int(meta["sr"]), int(meta["f0"]), len(meta["speakers"]))
    config["train"]["epochs"] = int(meta["epochs"])
    config["train"]["batch_size"] = int(meta["batch_size"])
    config["speaker_info"] = meta["speakers"]
    config["experiment"] = {"id": meta["id"], "name": meta["name"], "preprocess": meta.get("preprocess", {})}
    _write_json(exp_dir / "config.json", config)
    return meta


def load_config(exp_id: str) -> dict[str, Any]:
    exp_dir = exp_dir_for(exp_id)
    return json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))


def save_config(exp_id: str, config: dict[str, Any]) -> None:
    _write_json(exp_dir_for(exp_id) / "config.json", config)


def load_state(exp_id: str) -> dict[str, Any]:
    path = exp_dir_for(exp_id) / "state.json"
    if not path.is_file():
        return {"status": "created", "stages": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"status": "created", "stages": {}}


def save_state(exp_id: str, state: dict[str, Any]) -> None:
    state["updated_at"] = now_iso()
    _write_json(exp_dir_for(exp_id) / "state.json", state)


def read_manifest(exp_id: str) -> dict[str, Any]:
    path = exp_dir_for(exp_id) / "dataset_manifest.json"
    if not path.is_file():
        return {"entries": [], "next_audio": 1}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("entries", [])
            data.setdefault("next_audio", len(data["entries"]) + 1)
            return data
    except Exception:
        pass
    return {"entries": [], "next_audio": 1}


def write_manifest(exp_id: str, manifest: dict[str, Any]) -> None:
    _write_json(exp_dir_for(exp_id) / "dataset_manifest.json", manifest)


def manifest_entries(exp_id: str) -> list[dict[str, Any]]:
    return list(read_manifest(exp_id).get("entries", []))


def _safe_filename(filename: str) -> str:
    name = Path(filename or "audio.wav").name
    name = re.sub(r"[^A-Za-z0-9._\- ()\[\]]+", "_", name).strip(" .")
    return name[:100] or "audio.wav"


def add_dataset_audio(exp_id: str, data: bytes, filename: str, speaker_id: int = 0) -> dict[str, Any]:
    meta = read_experiment(exp_id)
    speakers = meta.get("speakers", [])
    if speaker_id < 0 or speaker_id >= len(speakers):
        raise ValueError(f"Locuteur invalide: {speaker_id}")
    suffix = Path(filename).suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise ValueError(f"Format audio non pris en charge: {suffix or 'inconnu'}")
    # Validate the audio before storing it.
    try:
        info = probe_audio(data)
    except AudioError as exc:
        raise ValueError(str(exc)) from exc
    exp_dir = exp_dir_for(exp_id)
    manifest = read_manifest(exp_id)
    audio_no = int(manifest.get("next_audio", len(manifest["entries"]) + 1))
    safe = _safe_filename(filename)
    entry_id = f"a{audio_no:04d}"
    rel_path = Path("raw") / f"spk_{speaker_id}" / f"{entry_id}_{safe}"
    dest = exp_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    entry = {
        "id": entry_id,
        "path": rel_path.as_posix(),
        "filename": safe,
        "original_name": Path(filename).name,
        "speaker_id": int(speaker_id),
        "speaker_name": speakers[speaker_id]["name"],
        "size_bytes": len(data),
        "duration": round(float(info.get("duration") or 0), 3),
        "sample_rate": int(info.get("sample_rate") or 0),
        "channels": int(info.get("channels") or 0),
        "added_at": now_iso(),
    }
    manifest["entries"].append(entry)
    manifest["next_audio"] = audio_no + 1
    write_manifest(exp_id, manifest)
    meta["updated_at"] = now_iso()
    _write_json(exp_dir / "experiment.json", meta)
    return entry


def import_dataset_folder(exp_id: str, folder: str, speaker_id: int = 0, recursive: bool = True) -> list[dict[str, Any]]:
    """Import audio files from a local folder (subfolders become speakers)."""
    src = Path(folder).expanduser()
    if not src.is_dir():
        raise ValueError(f"Dossier introuvable: {folder}")
    meta = read_experiment(exp_id)
    speakers = meta.get("speakers", [])
    manifest = read_manifest(exp_id)
    added: list[dict[str, Any]] = []
    subdirs = [p for p in sorted(src.iterdir()) if p.is_dir()] if recursive else []
    jobs: list[tuple[Path, int]] = []
    if subdirs:
        for i, sub in enumerate(subdirs):
            sid = min(i, len(speakers) - 1)
            for p in sorted(sub.rglob("*") if recursive else sub.iterdir()):
                if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS:
                    jobs.append((p, sid))
    for p in sorted(src.iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS:
            jobs.append((p, int(speaker_id)))
    if not jobs:
        raise ValueError("Aucun fichier audio trouvé dans ce dossier")
    for p, sid in jobs[:2000]:
        try:
            entry = add_dataset_audio(exp_id, p.read_bytes(), p.name, sid)
            added.append(entry)
        except ValueError:
            continue
    return added


def remove_dataset_audio(exp_id: str, entry_id: str) -> bool:
    manifest = read_manifest(exp_id)
    entries = manifest.get("entries", [])
    keep = []
    removed = None
    for entry in entries:
        if entry.get("id") == entry_id and removed is None:
            removed = entry
        else:
            keep.append(entry)
    if removed is None:
        return False
    manifest["entries"] = keep
    write_manifest(exp_id, manifest)
    exp_dir = exp_dir_for(exp_id)
    try:
        (exp_dir / removed["path"]).unlink(missing_ok=True)
    except OSError:
        pass
    return True


def delete_experiment(exp_id: str) -> bool:
    exp_dir = exp_dir_for(exp_id)
    if not exp_dir.is_dir():
        return False
    shutil.rmtree(exp_dir, ignore_errors=False)
    return True


def _latest_epoch(exp_dir: Path, prefix: str) -> int:
    best = 0
    for p in exp_dir.glob(f"{prefix}_*.pth"):
        try:
            best = max(best, int(p.stem.split("_")[-1]))
        except ValueError:
            continue
    return best


def _read_metrics(exp_dir: Path) -> list[dict[str, Any]]:
    path = exp_dir / "metrics.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()[-500:]:
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def experiment_summary(exp_id: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = meta or read_experiment(exp_id)
    exp_dir = exp_dir_for(exp_id)
    state = load_state(exp_id)
    entries = manifest_entries(exp_id)
    stages: dict[str, Any] = {}
    pp_done = bool(state.get("stages", {}).get("preprocess", {}).get("done"))
    slices_manifest = exp_dir / "slices_manifest.json"
    slices_count = 0
    if slices_manifest.is_file():
        try:
            slices_count = len(json.loads(slices_manifest.read_text(encoding="utf-8")).get("slices", []))
        except Exception:
            slices_count = 0
    stages["preprocess"] = {
        "done": pp_done,
        "slices": slices_count,
        "files": len(entries),
        "total_duration": round(sum(float(e.get("duration") or 0) for e in entries), 2),
        "last": state.get("stages", {}).get("preprocess", {}),
    }
    feat_dir = exp_dir / ("3_feature256" if meta["version"] == "v1" else "3_feature768")
    f0_count = len(list((exp_dir / "2a_f0").glob("*.npy"))) if (exp_dir / "2a_f0").is_dir() else 0
    feat_count = len(list(feat_dir.glob("*.npy"))) if feat_dir.is_dir() else 0
    stages["features"] = {
        "done": bool(state.get("stages", {}).get("features", {}).get("done")) and feat_count > 0,
        "count": feat_count,
        "f0_count": f0_count,
        "last": state.get("stages", {}).get("features", {}),
    }
    indexes = sorted([p.name for p in exp_dir.glob("added_*.index")])
    stages["index"] = {
        "done": bool(state.get("stages", {}).get("index", {}).get("done")) and bool(indexes),
        "indexes": indexes,
        "last": state.get("stages", {}).get("index", {}),
    }
    latest_epoch = _latest_epoch(exp_dir, "G")
    weights_path = LOGS_DIR.parent / "assets" / "weights" / f"{exp_id}.pth"
    stages["train"] = {
        "done": bool(state.get("stages", {}).get("train", {}).get("done")),
        "epoch": latest_epoch or int(state.get("stages", {}).get("train", {}).get("epoch") or 0),
        "target_epochs": int(meta.get("epochs", 100)),
        "model_path": str(weights_path) if weights_path.is_file() else None,
        "model_ready": weights_path.is_file(),
        "last": state.get("stages", {}).get("train", {}),
    }
    metrics = _read_metrics(exp_dir)
    logs: dict[str, str] = {}
    for name in ("preprocess.log", "extract.log", "train.log", "index.log"):
        p = exp_dir / name
        if p.is_file():
            try:
                logs[name] = "\n".join(p.read_text(encoding="utf-8", errors="ignore").splitlines()[-80:])
            except Exception:
                logs[name] = ""
    return {
        **meta,
        "status": state.get("status", "created"),
        "stages": stages,
        "metrics": metrics[-200:],
        "logs": logs,
        "has_dataset": len(entries) > 0,
        "model_id": weights_path.name if weights_path.is_file() else None,
        "index_files": indexes,
    }


def list_experiments() -> list[dict[str, Any]]:
    ensure_dirs()
    result = []
    for exp_dir in sorted(LOGS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not exp_dir.is_dir() or not (exp_dir / "experiment.json").is_file():
            continue
        try:
            result.append(experiment_summary(exp_dir.name))
        except Exception:
            continue
    return result
