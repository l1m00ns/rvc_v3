"""Per-feature dependency detection and on-demand installation.

RVC Studio checks every dependency at startup and before a feature is used.
Packages are installed only when the matching feature is needed.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from backend.config import ASSETS_DIR

Logger = Callable[[str], None]
Progress = Callable[[float, str], None]
StopCheck = Callable[[], bool]

# feature id -> metadata. ``imports`` are module names, ``pip`` the packages to install.
FEATURES: dict[str, dict[str, Any]] = {
    "base": {
        "label": "Moteur de base",
        "description": "Interface, API, lecture audio et calcul numérique.",
        "imports": ["fastapi", "uvicorn", "httpx", "numpy", "scipy", "soundfile", "librosa", "torch", "psutil"],
        "pip": ["fastapi", "uvicorn", "httpx", "numpy", "scipy", "soundfile", "librosa", "torch", "psutil"],
        "optional": False,
    },
    "conversion": {
        "label": "Conversion & ONNX",
        "description": "Retrieval FAISS, rééchantillonnage soxr, décodage av, export/lecture ONNX.",
        "imports": ["onnxruntime", "onnx", "faiss", "sklearn", "soxr", "av"],
        "pip": ["onnxruntime", "onnx", "faiss-cpu", "scikit-learn", "soxr", "av"],
        "optional": False,
    },
    "training": {
        "label": "Entraînement",
        "description": "Entraînement GAN, tokenisation HuBERT (transformers).",
        "imports": ["transformers", "faiss", "tokenizers"],
        "pip": ["transformers", "faiss-cpu"],
        "optional": False,
    },
    "harvest": {
        "label": "F0 Harvest / DIO (pyworld)",
        "description": "Extraction de hauteur qualité studio (Harvest) et ultra-rapide (DIO).",
        "imports": ["pyworld"],
        "pip": ["pyworld"],
        "optional": False,
    },
    "crepe": {
        "label": "F0 CREPE (optionnel)",
        "description": "Estimateur de hauteur neuronal (torchcrepe).",
        "imports": ["torchcrepe"],
        "pip": ["torchcrepe"],
        "optional": True,
    },
    "fcpe": {
        "label": "F0 FCPE (optionnel)",
        "description": "Estimateur de hauteur rapide (torchfcpe).",
        "imports": ["torchfcpe"],
        "pip": ["torchfcpe"],
        "optional": True,
    },
    "separation": {
        "label": "Séparation vocale UVR",
        "description": "audio-separator + modèles UVR MDX-Net ONNX.",
        "imports": ["audio_separator", "onnxruntime", "soundfile"],
        "pip": ["audio-separator", "onnxruntime", "soundfile"],
        "optional": False,
    },
    "ffmpeg": {
        "label": "FFmpeg",
        "description": "Encodage MP3/M4A/OGG/OPUS et décodage universel.",
        "imports": [],
        "pip": ["imageio-ffmpeg"],
        "binaries": ["ffmpeg"],
        "optional": False,
    },
    "camera": {
        "label": "Caméra & face swap",
        "description": "OpenCV, ONNX Runtime et Pillow pour l’échange de visage en direct.",
        "imports": ["cv2", "onnxruntime", "PIL"],
        "pip": ["opencv-python-headless", "onnxruntime", "Pillow"],
        "optional": True,
    },
}


def _module_ok(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _ffmpeg_ok() -> bool:
    for candidate in (
        ASSETS_DIR / "bin" / "ffmpeg.exe",
        ASSETS_DIR / "bin" / "ffmpeg",
    ):
        if candidate.is_file():
            return True
    return shutil.which("ffmpeg") is not None


def _feature_status(feature_id: str, meta: dict[str, Any]) -> dict[str, Any]:
    missing: list[str] = []
    for mod in meta.get("imports", []):
        if not _module_ok(mod):
            missing.append(mod)
    binaries_missing: list[str] = []
    for binary in meta.get("binaries", []):
        if binary == "ffmpeg":
            if not _ffmpeg_ok():
                binaries_missing.append("ffmpeg")
        elif shutil.which(binary) is None:
            binaries_missing.append(binary)
    supported = True
    if feature_id == "camera" and platform.system() not in ("Windows", "Linux", "Darwin"):
        supported = False
    installed = not missing and not binaries_missing
    return {
        "id": feature_id,
        "label": meta["label"],
        "description": meta["description"],
        "optional": bool(meta.get("optional", False)),
        "installed": installed,
        "missing": missing + binaries_missing,
        "pip": list(meta.get("pip", [])),
        "supported": supported,
    }


def check_all() -> list[dict[str, Any]]:
    """Inspect every feature (fast, no import of heavy modules)."""
    return [_feature_status(fid, meta) for fid, meta in FEATURES.items()]


def feature_deps(feature_id: str) -> dict[str, Any]:
    if feature_id not in FEATURES:
        raise ValueError(f"Fonctionnalité inconnue: {feature_id}")
    return _feature_status(feature_id, FEATURES[feature_id])


def install_feature(
    feature_id: str,
    *,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    """Install the pip packages (and binaries) required by one feature."""
    if feature_id not in FEATURES:
        raise ValueError(f"Fonctionnalité inconnue: {feature_id}")
    meta = FEATURES[feature_id]
    status = _feature_status(feature_id, meta)
    if status["installed"]:
        if progress:
            progress(1.0, f"{meta['label']} déjà installé")
        return {"feature": feature_id, "installed": True, "installed_packages": [], "already": True}

    installed_packages: list[str] = []
    if feature_id == "ffmpeg":
        from backend.core.audio import ensure_ffmpeg_in_path

        ensure_ffmpeg_in_path()
        installed_packages.append("ffmpeg")
    pip_pkgs = [p for p in meta.get("pip", []) if p]
    # Only install packages that are actually missing (or all listed when a module lacks a mapping).
    if pip_pkgs and feature_id != "ffmpeg":
        cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", *pip_pkgs]
        if log:
            log(f"[Dépendances] pip install {' '.join(pip_pkgs)}")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        start = time.time()
        tail: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                tail.append(line)
                if len(tail) > 40:
                    tail = tail[-40:]
                if log and ("Collecting" in line or "Installing" in line or "Successfully" in line or "Downloading" in line or "ERROR" in line):
                    log(f"[pip] {line[:200]}")
            if should_stop and should_stop():
                proc.kill()
                from backend.core.errors import JobCancelled

                raise JobCancelled()
            if progress:
                frac = min(0.95, 0.1 + 0.8 * (1 - 1 / (1 + (time.time() - start) / 10.0)))
                progress(frac, f"Installation de {meta['label']}…")
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"pip install a échoué (code {code}) : " + " | ".join(tail[-6:]))
        installed_packages.extend(pip_pkgs)
        # Drop cached import finders so freshly installed modules are visible.
        importlib.invalidate_caches()
    if feature_id == "ffmpeg":
        # ffmpeg is provided through imageio-ffmpeg if no binary exists.
        from backend.core.audio import get_ffmpeg_exe

        get_ffmpeg_exe()
        installed_packages.append("ffmpeg")

    final = _feature_status(feature_id, meta)
    if not final["installed"]:
        raise RuntimeError(f"Dépendances toujours manquantes après installation : {', '.join(final['missing'])}")
    if progress:
        progress(1.0, f"{meta['label']} installé")
    if log:
        log(f"[Dépendances] {meta['label']} prêt")
    return {"feature": feature_id, "installed": True, "installed_packages": installed_packages}
