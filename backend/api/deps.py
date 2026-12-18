"""Shared helpers for API routers."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import Request

from backend.config import OUTPUTS_DIR, project_relative, safe_join


def ok(data: Any = None, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": True}
    if isinstance(data, dict):
        payload.update(data)
    elif data is not None:
        payload["data"] = data
    payload.update(extra)
    return payload


async def json_body(request: Request) -> dict[str, Any]:
    try:
        data = await request.json()
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def output_url(path: Path | str) -> str:
    """Public URL for a file stored inside outputs/."""
    p = Path(path).resolve()
    outputs = OUTPUTS_DIR.resolve()
    try:
        rel = p.relative_to(outputs).as_posix()
    except ValueError:
        rel = p.name
    return "/files/" + quote(rel)


def relative_output(path: Path | str) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(OUTPUTS_DIR.resolve()).as_posix()
    except ValueError:
        return p.name


def to_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on", "oui")


def to_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def list_output_files(limit: int = 300, category: str | None = None) -> list[dict[str, Any]]:
    if not OUTPUTS_DIR.is_dir():
        return []
    files: list[dict[str, Any]] = []
    for p in OUTPUTS_DIR.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(OUTPUTS_DIR).as_posix()
        if p.name.startswith(".") or ".tmp" in p.name:
            continue
        cat = rel.split("/", 1)[0] if "/" in rel else "root"
        if category and cat != category:
            continue
        st = p.stat()
        ext = p.suffix.lower().lstrip(".")
        files.append(
            {
                "name": p.name,
                "rel_path": rel,
                "url": "/files/" + quote(rel),
                "category": cat,
                "ext": ext,
                "kind": "audio" if ext in ("wav", "mp3", "flac", "ogg", "m4a", "opus", "aac") else ext or "file",
                "size_bytes": st.st_size,
                "modified_at": st.st_mtime,
            }
        )
    files.sort(key=lambda f: f["modified_at"], reverse=True)
    return files[:limit]


def delete_output_file(rel_path: str) -> dict[str, Any]:
    target = safe_join(OUTPUTS_DIR, rel_path)
    if not target.is_file():
        raise FileNotFoundError("Fichier de sortie introuvable")
    target.unlink()
    # Clean up empty parent folders inside outputs/.
    parent = target.parent
    while parent != OUTPUTS_DIR and parent.is_dir():
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent
    return {"deleted": rel_path}


def guess_audio_format(filename: str, fallback: str = "wav") -> str:
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext in ("wav", "flac", "ogg", "mp3", "m4a", "opus", "aac", "mp4"):
        return "m4a" if ext in ("aac", "mp4") else ext
    return fallback
