"""Central configuration and paths for RVC Studio."""

from __future__ import annotations

import json
import os
import platform
import socket
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("RVC_STUDIO_ROOT", Path(__file__).resolve().parent.parent)).resolve()

ASSETS_DIR = ROOT / "assets"
WEIGHTS_DIR = ASSETS_DIR / "weights"
INDICES_DIR = ASSETS_DIR / "indices"
HUBERT_DIR = ASSETS_DIR / "hubert_base"
RMVPE_DIR = ASSETS_DIR / "rmvpe"
FCPE_DIR = ASSETS_DIR / "fcpe"
PRETRAINED_V1_DIR = ASSETS_DIR / "pretrained"
PRETRAINED_V2_DIR = ASSETS_DIR / "pretrained_v2"
ONNX_DIR = ASSETS_DIR / "onnx"
SEPARATION_DIR = ASSETS_DIR / "uvr"
MUTE_DIR = ROOT / "logs" / "mute"
LOGS_DIR = ROOT / "logs"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
UPLOADS_DIR = ROOT / "uploads"
DATASETS_DIR = ROOT / "datasets"
CONFIG_DIR = ROOT / "config"
SETTINGS_FILE = CONFIG_DIR / "settings.json"
REGISTRY_FILE = MODELS_DIR / "registry.json"
FRONTEND_DIST = ROOT / "dist"

DEFAULT_HOST = os.environ.get("RVC_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("RVC_PORT", "7865"))


def ensure_dirs() -> None:
    for path in (
        ASSETS_DIR,
        WEIGHTS_DIR,
        INDICES_DIR,
        HUBERT_DIR,
        RMVPE_DIR,
        PRETRAINED_V1_DIR,
        PRETRAINED_V2_DIR,
        ONNX_DIR,
        SEPARATION_DIR,
        LOGS_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        UPLOADS_DIR,
        DATASETS_DIR,
        CONFIG_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


DEFAULT_SETTINGS: dict[str, Any] = {
    "device": "auto",
    "output_format": "wav",
    "default_f0_method": "harvest",
    "cpu_threads": 0,
    "hf_endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
}


def load_settings() -> dict[str, Any]:
    ensure_dirs()
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.is_file():
        try:
            stored = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                settings.update(stored)
        except (OSError, json.JSONDecodeError):
            pass
    return settings


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    settings = load_settings()
    for key, value in updates.items():
        if key in DEFAULT_SETTINGS and value is not None:
            settings[key] = value
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    return settings


def hf_endpoint() -> str:
    return str(load_settings().get("hf_endpoint") or "https://huggingface.co").rstrip("/")


def get_device_preference() -> str:
    env = os.environ.get("RVC_DEVICE")
    if env:
        return env
    return str(load_settings().get("device") or "auto")


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def project_relative(path: Path | str) -> str:
    """Return a path relative to the project root when possible (for API payloads)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def safe_join(base: Path, *parts: str) -> Path:
    """Join path parts and make sure the result stays inside *base*."""
    candidate = (base / Path(*parts)).resolve()
    base_resolved = base.resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise ValueError("Chemin hors du dossier autorisé")
    return candidate


@lru_cache(maxsize=1)
def platform_info() -> dict[str, Any]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "root": str(ROOT),
    }
