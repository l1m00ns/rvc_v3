"""Local model registry: scanning, metadata, import, extraction, merge and deletion."""

from __future__ import annotations

import io
import json
import re
import shutil
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

from backend.config import (
    INDICES_DIR,
    MODELS_DIR,
    ONNX_DIR,
    REGISTRY_FILE,
    WEIGHTS_DIR,
    ensure_dirs,
    project_relative,
)
from backend.core.errors import ConflictError, NotFoundError
from backend.rvc.checkpoint import (
    extract_small_model,
    inspect_model_file,
    merge_models,
    update_model_info,
)

_INSPECT_CACHE: dict[str, tuple[float, int, dict[str, Any]]] = {}


def _safe_filename(filename: str, allowed_exts: tuple[str, ...]) -> str:
    name = Path(filename or "").name.strip()
    name = re.sub(r"[^\w.\-() +\[\]]+", "_", name, flags=re.UNICODE).strip(" .")
    if not name:
        raise ValueError("Nom de fichier invalide")
    ext = Path(name).suffix.lower()
    if ext not in allowed_exts:
        raise ValueError(f"Extension non prise en charge (attendu: {', '.join(allowed_exts)})")
    return name


def _unique_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem, suffix = candidate.stem, candidate.suffix
    n = 2
    while (directory / f"{stem}_{n}{suffix}").exists():
        n += 1
    return directory / f"{stem}_{n}{suffix}"


def load_registry() -> dict[str, Any]:
    ensure_dirs()
    if REGISTRY_FILE.is_file():
        try:
            data = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("models", {})
                data.setdefault("indices", {})
                return data
        except Exception:
            pass
    return {"models": {}, "indices": {}}


def save_registry(registry: dict[str, Any]) -> None:
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(REGISTRY_FILE)


def _inspect_cached(path: Path) -> dict[str, Any]:
    key = str(path.resolve())
    try:
        st = path.stat()
    except OSError as exc:
        return {"error": str(exc)}
    cached = _INSPECT_CACHE.get(key)
    if cached and cached[0] == st.st_mtime and cached[1] == st.st_size:
        return cached[2]
    try:
        info = inspect_model_file(path)
    except Exception as exc:
        info = {"error": str(exc)}
    info = dict(info)
    info.pop("path", None)
    _INSPECT_CACHE[key] = (st.st_mtime, st.st_size, info)
    return info


def _auto_index_for(stem: str, registry: dict[str, Any], filename: str) -> str | None:
    entry = registry.get("models", {}).get(filename, {})
    configured = entry.get("index_path")
    if configured:
        p = Path(configured)
        if p.is_file():
            return str(p)
    if not INDICES_DIR.is_dir():
        return None
    low = stem.lower()
    candidates = sorted(INDICES_DIR.glob("*.index"))
    for c in candidates:
        if low and low in c.stem.lower():
            return str(c)
    return None


def list_models() -> list[dict[str, Any]]:
    ensure_dirs()
    registry = load_registry()
    results: list[dict[str, Any]] = []
    for directory, kind in ((WEIGHTS_DIR, "pth"), (ONNX_DIR, "onnx")):
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() not in (".pth", ".onnx"):
                continue
            if path.name.startswith(".") or path.name.endswith(".part") or path.name.endswith(".tmp"):
                continue
            meta = _inspect_cached(path)
            user = registry.get("models", {}).get(path.name, {})
            st = path.stat()
            entry = {
                "id": path.name,
                "filename": path.name,
                "display_name": user.get("display_name") or path.stem,
                "path": str(path),
                "relative_path": project_relative(path),
                "kind": kind,
                "version": meta.get("version"),
                "raw_version": meta.get("raw_version"),
                "sr": meta.get("sr"),
                "f0": bool(meta.get("f0", 0)),
                "n_spk": meta.get("n_spk", 1),
                "emb_channels": meta.get("emb_channels"),
                "info": user.get("info") or meta.get("info", ""),
                "speakers": meta.get("speakers") or [{"id": 0, "name": "Speaker 0"}],
                "size_bytes": st.st_size,
                "modified_at": st.st_mtime,
                "valid": "error" not in meta,
                "error": meta.get("error"),
                "index_path": _auto_index_for(path.stem, registry, path.name),
                "favorite": bool(user.get("favorite", False)),
                "icon": user.get("icon") or "",
                "color": user.get("color") or "",
                "tags": list(user.get("tags") or []),
                "notes": user.get("notes") or "",
            }
            results.append(entry)
    results.sort(key=lambda m: (not m["favorite"], m["display_name"].lower()))
    return results


def resolve_model_path(model_id: str) -> Path:
    name = Path(model_id or "").name
    if not name or name != model_id:
        raise ValueError("Identifiant de modèle invalide")
    for directory in (WEIGHTS_DIR, ONNX_DIR):
        p = directory / name
        if p.is_file() and p.suffix.lower() in (".pth", ".onnx"):
            return p
    raise NotFoundError(f"Modèle introuvable: {model_id}")


def get_model(model_id: str) -> dict[str, Any]:
    for m in list_models():
        if m["id"] == model_id:
            return m
    raise NotFoundError(f"Modèle introuvable: {model_id}")


def update_model_meta(model_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    path = resolve_model_path(model_id)
    registry = load_registry()
    entry = registry.setdefault("models", {}).setdefault(path.name, {})
    if "display_name" in updates and updates["display_name"] is not None:
        entry["display_name"] = str(updates["display_name"]).strip()[:80] or path.stem
    if "favorite" in updates and updates["favorite"] is not None:
        entry["favorite"] = bool(updates["favorite"])
    if "tags" in updates and updates["tags"] is not None:
        if isinstance(updates["tags"], str):
            tags = [t.strip() for t in updates["tags"].split(",") if t.strip()]
        else:
            tags = [str(t).strip() for t in updates["tags"] if str(t).strip()]
        entry["tags"] = tags[:20]
    if "notes" in updates and updates["notes"] is not None:
        entry["notes"] = str(updates["notes"])[:2000]
    if "icon" in updates and updates["icon"] is not None:
        entry["icon"] = str(updates["icon"]).strip()[:16]
    if "color" in updates and updates["color"] is not None:
        entry["color"] = str(updates["color"]).strip()[:24]
    if "index_path" in updates:
        ip = updates["index_path"]
        if not ip:
            entry["index_path"] = None
        else:
            p = Path(ip)
            if not p.is_file():
                # Allow passing just the index filename inside assets/indices.
                p = INDICES_DIR / Path(str(ip)).name
            if not p.is_file() or p.suffix.lower() != ".index":
                raise ValueError("Fichier d'index introuvable")
            entry["index_path"] = str(p.resolve())
    if "info" in updates and updates["info"] is not None and path.suffix.lower() == ".pth":
        new_info = str(updates["info"])[:400]
        try:
            update_model_info(path, new_info)
            entry["info"] = new_info
            _INSPECT_CACHE.pop(str(path.resolve()), None)
        except Exception as exc:
            raise ValueError(f"Impossible de modifier les informations du modèle: {exc}") from exc
    save_registry(registry)
    return get_model(path.name)


def delete_model(model_id: str) -> dict[str, Any]:
    path = resolve_model_path(model_id)
    try:
        from backend.rvc.inference import get_engine

        get_engine().unload(path)
    except Exception:
        pass
    path.unlink(missing_ok=True)
    for suffix in (".json",):
        side = path.with_suffix(suffix)
        if side.is_file():
            pass
    registry = load_registry()
    registry.get("models", {}).pop(path.name, None)
    save_registry(registry)
    _INSPECT_CACHE.pop(str(path.resolve()), None)
    return {"deleted": path.name}


def save_uploaded_model(filename: str, data: bytes) -> dict[str, Any]:
    ensure_dirs()
    name = _safe_filename(filename, (".pth", ".onnx"))
    ext = Path(name).suffix.lower()
    target_dir = ONNX_DIR if ext == ".onnx" else WEIGHTS_DIR
    target = _unique_path(target_dir, name)
    tmp = target.with_suffix(target.suffix + ".uploading")
    tmp.write_bytes(data)
    try:
        info = inspect_model_file(tmp)
        if ext == ".onnx" and info.get("error"):
            raise ValueError(info["error"])
        # Full training checkpoints (.pth without "config") are accepted so the
        # "Extraire un petit modèle" tool can process them; they are flagged invalid.
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    _INSPECT_CACHE.pop(str(target.resolve()), None)
    return get_model(target.name)


def save_uploaded_index(filename: str, data: bytes) -> dict[str, Any]:
    ensure_dirs()
    name = _safe_filename(filename, (".index",))
    target = _unique_path(INDICES_DIR, name)
    if not data.startswith(b"IxFI") and len(data) < 16:
        raise ValueError("Fichier d'index FAISS invalide")
    target.write_bytes(data)
    return {"filename": target.name, "path": str(target), "size_bytes": target.stat().st_size}


def list_indices() -> list[dict[str, Any]]:
    ensure_dirs()
    registry = load_registry()
    out = []
    used: dict[str, list[str]] = {}
    for m in list_models():
        if m.get("index_path"):
            used.setdefault(str(Path(m["index_path"]).resolve()), []).append(m["id"])
    for p in sorted(INDICES_DIR.glob("*.index")):
        st = p.stat()
        out.append(
            {
                "filename": p.name,
                "path": str(p),
                "size_bytes": st.st_size,
                "modified_at": st.st_mtime,
                "used_by": used.get(str(p.resolve()), []),
                "label": registry.get("indices", {}).get(p.name, {}).get("label") or p.stem,
            }
        )
    out.sort(key=lambda i: i["modified_at"], reverse=True)
    return out


def delete_index(filename: str) -> dict[str, Any]:
    name = Path(filename).name
    if name != filename:
        raise ValueError("Nom d'index invalide")
    p = INDICES_DIR / name
    if not p.is_file():
        raise NotFoundError("Index introuvable")
    p.unlink()
    registry = load_registry()
    for entry in registry.get("models", {}).values():
        if entry.get("index_path") and Path(entry["index_path"]).name == name:
            entry["index_path"] = None
    registry.get("indices", {}).pop(name, None)
    save_registry(registry)
    return {"deleted": name}


def extract_small_model_task(
    source_path: Path,
    output_filename: str,
    *,
    sr: int | None = None,
    f0: int | None = None,
    version: str | None = None,
    info: str = "",
    name: str = "",
) -> dict[str, Any]:
    ensure_dirs()
    name = _safe_filename(output_filename if output_filename.lower().endswith(".pth") else output_filename + ".pth", (".pth",))
    target = _unique_path(WEIGHTS_DIR, name)
    result = extract_small_model(
        source_path,
        target,
        name=name,
        sr=int(sr) if sr else None,
        version=version or None,
        f0=f0,
        info=info or f"Extrait de {source_path.name}",
    )
    _INSPECT_CACHE.pop(str(target.resolve()), None)
    return result


def merge_models_task(
    source_a: Path,
    source_b: Path,
    alpha: float,
    output_filename: str,
    *,
    info: str = "",
    version: str | None = None,
    sr: int | None = None,
    f0: int | None = None,
) -> dict[str, Any]:
    ensure_dirs()
    name = _safe_filename(output_filename if output_filename.lower().endswith(".pth") else output_filename + ".pth", (".pth",))
    target = _unique_path(WEIGHTS_DIR, name)
    result = merge_models(source_a, source_b, float(alpha), target, info=info, name=name, version=version, sr=sr, f0=f0)
    _INSPECT_CACHE.pop(str(target.resolve()), None)
    return result


def _import_zip_bytes(data: bytes) -> list[dict[str, Any]]:
    imported: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if info.is_dir() or info.file_size > 2 * 1024 * 1024 * 1024:
                continue
            name = Path(info.filename).name
            if not name or name.startswith("."):
                continue
            low = name.lower()
            try:
                if low.endswith((".pth", ".onnx")):
                    imported.append({"model": save_uploaded_model(name, zf.read(info))})
                elif low.endswith(".index"):
                    imported.append({"index": save_uploaded_index(name, zf.read(info))})
            except Exception as exc:
                imported.append({"filename": name, "error": str(exc)})
    return imported


def import_upload_bytes(filename: str, data: bytes) -> list[dict[str, Any]]:
    """Import a .pth/.onnx/.index/.zip payload into the library (auto-extracting zips)."""
    name = Path(filename or "").name
    ext = Path(name).suffix.lower()
    if ext == ".zip":
        return _import_zip_bytes(data)
    if ext in (".pth", ".onnx"):
        return [{"model": save_uploaded_model(name, data)}]
    if ext == ".index":
        return [{"index": save_uploaded_index(name, data)}]
    raise ValueError(f"Type de fichier non pris en charge: {ext or name}")


def bulk_import_uploads(items: list[tuple[str, bytes]]) -> dict[str, Any]:
    imported: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for filename, data in items:
        try:
            imported.extend(import_upload_bytes(filename, data))
        except Exception as exc:
            errors.append({"filename": Path(filename).name, "error": str(exc)})
    return {"imported": imported, "errors": errors, "count": len(imported)}


def import_folder(folder: str, recursive: bool = True) -> dict[str, Any]:
    p = Path(str(folder or "")).expanduser()
    if not p.is_dir():
        raise ValueError(f"Dossier introuvable: {folder}")
    pattern = "**/*" if recursive else "*"
    imported: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    count = 0
    for f in sorted(p.glob(pattern)):
        if not f.is_file() or f.suffix.lower() not in (".pth", ".onnx", ".index", ".zip"):
            continue
        if f.name.startswith("."):
            continue
        try:
            if f.stat().st_size > 2 * 1024 * 1024 * 1024:
                raise ValueError("Fichier trop volumineux (max 2 Go)")
            res = import_upload_bytes(f.name, f.read_bytes())
            for item in res:
                if item.get("error"):
                    errors.append({"filename": str(f), "error": item.get("error")})
                else:
                    imported.append(item)
                    count += 1
        except Exception as exc:
            errors.append({"filename": str(f), "error": str(exc)})
    return {"folder": str(p), "imported": imported, "errors": errors, "count": count}


def model_stats() -> dict[str, Any]:
    models = list_models()
    indices = list_indices()
    return {
        "models": len(models),
        "pth": sum(1 for m in models if m["kind"] == "pth"),
        "onnx": sum(1 for m in models if m["kind"] == "onnx"),
        "indices": len(indices),
        "total_model_bytes": sum(m["size_bytes"] for m in models),
        "total_index_bytes": sum(i["size_bytes"] for i in indices),
    }
