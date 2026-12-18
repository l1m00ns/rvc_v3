"""Vocal / instrumental separation powered by UVR MDX-Net ONNX models."""

from __future__ import annotations

import logging
import os
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy import signal

from backend.config import SEPARATION_DIR, ensure_dirs
from backend.core.audio import ensure_ffmpeg_in_path, save_audio
from backend.core.errors import JobCancelled

logger = logging.getLogger(__name__)

Logger = Callable[[str], None]
Progress = Callable[[float, str], None]
StopCheck = Callable[[], bool]

# Verified UVR model files available through audio-separator's model index.
UVR_MODELS: list[dict[str, Any]] = [
    {
        "filename": "UVR-MDX-NET-Inst_HQ_3.onnx",
        "label": "UVR-MDX-NET Inst HQ 3",
        "description": "Séparation chant / instrumental, haute qualité (MDX-Net ONNX).",
        "default": True,
    },
    {
        "filename": "UVR-MDX-NET-Voc_FT.onnx",
        "label": "UVR-MDX-NET Voc FT",
        "description": "Spécialisé voix, rapide (MDX-Net ONNX).",
    },
    {
        "filename": "UVR-MDX-NET-Inst_Main.onnx",
        "label": "UVR-MDX-NET Inst Main",
        "description": "Modèle instrumental principal, équilibré (MDX-Net ONNX).",
    },
    {
        "filename": "Kim_Vocal_2.onnx",
        "label": "Kim Vocal 2",
        "description": "Extraction vocale agressive (MDX-Net ONNX).",
    },
]


def _emit(logger_fn: Logger | None, message: str) -> None:
    if logger_fn:
        try:
            logger_fn(message)
        except Exception:
            pass
    else:
        print(message, flush=True)


def list_uvr_models() -> list[dict[str, Any]]:
    """Return known models with their local installation status."""
    ensure_dirs()
    out = []
    for item in UVR_MODELS:
        local = SEPARATION_DIR / item["filename"]
        out.append(
            {
                **item,
                "installed": local.is_file(),
                "size_bytes": local.stat().st_size if local.is_file() else None,
                "path": str(local),
            }
        )
    return out


def _fallback_separate(wav_path: Path, out_dir: Path, sr_target: int | None = None) -> list[dict[str, Any]]:
    """DSP fallback (mid/side + spectral gating) when audio-separator is unavailable."""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if audio.shape[1] >= 2:
        left, right = audio[:, 0], audio[:, 1]
        mid = (left + right) * 0.5
        side = (left - right) * 0.5
        # Center-panned voice is mostly in mid; remove bass/treble from side.
        sos = signal.butter(4, [120, 9000], btype="bandpass", fs=sr, output="sos")
        vocal_est = side + 0.35 * signal.sosfilt(sos, mid)
        inst_est = audio - vocal_est[:, None]
    else:
        mono = audio[:, 0]
        # Mono fallback: band-passed center extraction; imperfect by nature.
        sos = signal.butter(4, [150, 8000], btype="bandpass", fs=sr, output="sos")
        vocal_est = 0.7 * signal.sosfilt(sos, mono)
        inst_est = mono - vocal_est
    voc = vocal_est if vocal_est.ndim == 2 else np.stack([vocal_est, vocal_est], axis=1)
    ins = inst_est if inst_est.ndim == 2 else np.stack([inst_est, inst_est], axis=1)
    results = []
    for stem, data in (("Vocals", voc), ("Instrumental", ins)):
        path = out_dir / f"{wav_path.stem}_({stem})_dsp.wav"
        save_audio(str(path), data, sr, fmt="wav")
        results.append({"stem": stem, "filename": path.name, "path": str(path), "sr": sr, "engine": "dsp-fallback"})
    return results


def separate_file(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    model_filename: str = "UVR-MDX-NET-Inst_HQ_3.onnx",
    output_format: str = "wav",
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    """Separate a file into vocals and instrumental stems.

    Uses audio-separator (UVR MDX-Net ONNX) when installed, otherwise a DSP fallback.
    """
    ensure_dirs()
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not input_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable: {input_path}")
    if should_stop and should_stop():
        raise JobCancelled()
    t0 = time.time()
    _emit(log, f"[Séparation] Entrée: {input_path.name} · modèle {model_filename}")
    if progress:
        progress(0.05, "Chargement du modèle de séparation…")

    results: list[dict[str, Any]] = []
    engine = "uvr"
    try:
        ensure_ffmpeg_in_path()
        from audio_separator.separator import Separator

        fmt = output_format.upper()
        if fmt not in ("WAV", "FLAC", "MP3"):
            fmt = "WAV"
        # Clean previous outputs for this input to avoid stem mix-ups.
        sep = Separator(
            output_dir=str(output_dir.resolve()),
            model_file_dir=str(SEPARATION_DIR.resolve()),
            output_format=fmt,
            use_soundfile=True,
            log_level=logging.WARNING,
        )
        sep.load_model(model_filename=model_filename)
        _emit(log, "[Séparation] Modèle chargé, traitement en cours…")
        if progress:
            progress(0.25, "Séparation en cours…")
        if should_stop and should_stop():
            raise JobCancelled()
        output_files = sep.separate(str(input_path.resolve()))
        if progress:
            progress(0.9, "Finalisation des pistes…")
        for name in output_files or []:
            path = output_dir / Path(name).name
            if not path.is_file():
                # Some versions return paths relative to the separator archive dir.
                candidate = Path(name)
                if candidate.is_file():
                    path = candidate
            if not path.is_file():
                continue
            low_name = path.name.lower()
            if "(vocals)" in low_name or "vocal" in low_name.split("_(")[-1][:20] and "instrumental" not in low_name:
                stem = "Vocals"
            else:
                stem = "Instrumental"
            try:
                info = sf.info(str(path))
                sr_val, dur = int(info.samplerate), round(info.duration, 2)
            except Exception:
                sr_val, dur = None, None
            results.append(
                {
                    "stem": stem,
                    "filename": path.name,
                    "path": str(path),
                    "sr": sr_val,
                    "duration": dur,
                    "engine": engine,
                }
            )
        if not results:
            raise RuntimeError("audio-separator n'a produit aucun fichier")
    except JobCancelled:
        raise
    except Exception as exc:
        engine = "dsp-fallback"
        _emit(
            log,
            f"[Séparation] audio-separator indisponible ({type(exc).__name__}: {exc}). "
            "Utilisation du mode DSP de secours.",
        )
        logger.warning("Separation fallback:\n%s", traceback.format_exc())
        results = _fallback_separate(input_path, output_dir)

    if should_stop and should_stop():
        raise JobCancelled()
    # Sort so vocals come first.
    results.sort(key=lambda r: 0 if r["stem"] == "Vocals" else 1)
    # Best-effort peak normalisation to -0.5 dBFS for each stem.
    for item in results:
        try:
            data, sr = sf.read(item["path"], dtype="float32", always_2d=True)
            peak = float(np.max(np.abs(data))) if data.size else 0.0
            if peak > 0.98:
                data = data / peak * 0.94
                save_audio(item["path"], data, sr, fmt=Path(item["path"]).suffix.lstrip(".").lower() or "wav")
                item["peak_normalized"] = True
        except Exception:
            pass
    elapsed = round(time.time() - t0, 2)
    _emit(log, f"[Séparation] Terminé en {elapsed}s · {len(results)} piste(s) · moteur {engine}")
    if progress:
        progress(1.0, f"Séparation terminée ({len(results)} pistes)")
    return {"engine": engine, "elapsed": elapsed, "stems": results}
