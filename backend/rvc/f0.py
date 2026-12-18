"""F0 (pitch) extraction backends and RVC quantisation helpers."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import RMVPE_DIR

logger = logging.getLogger(__name__)

SR = 16000
WINDOW = 160
F0_MIN = 50.0
F0_MAX = 1100.0
F0_MEL_MIN = 1127.0 * np.log(1.0 + F0_MIN / 700.0)
F0_MEL_MAX = 1127.0 * np.log(1.0 + F0_MAX / 700.0)

_RMVPE_LOCK = threading.Lock()
_RMVPE_CACHE: dict[tuple[str, str, bool], Any] = {}

F0_METHODS = {
    "harvest": "Harvest (pyworld) — qualité studio, chant & parole",
    "rmvpe": "RMVPE — précis et rapide (temps réel)",
    "pm": "PM (Praat / PYIN) — classique",
    "dio": "DIO (pyworld) — très rapide",
    "crepe": "CREPE — neuronal (si torchcrepe installé)",
    "fcpe": "FCPE — rapide (si torchfcpe installé)",
}


def get_rmvpe(model_dir: Path | None = None, device: str | torch.device = "cpu", is_half: bool = False):
    from .rmvpe import RMVPE

    model_dir = Path(model_dir or RMVPE_DIR)
    model_path = model_dir / "rmvpe.pt"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Modèle RMVPE introuvable: {model_path}. Téléchargez les ressources requises."
        )
    dev = torch.device(device)
    half = bool(is_half) and dev.type == "cuda"
    key = (str(model_dir.resolve()), dev.type if dev.type != "cuda" else str(dev), half)
    with _RMVPE_LOCK:
        inst = _RMVPE_CACHE.get(key)
        if inst is None:
            inst = RMVPE(str(model_path), is_half=half, device=str(dev))
            _RMVPE_CACHE[key] = inst
        return inst


def clear_rmvpe_cache() -> None:
    with _RMVPE_LOCK:
        _RMVPE_CACHE.clear()


def _pyin_f0(
    audio: np.ndarray,
    *,
    fmin: float = 50.0,
    fmax: float = 1100.0,
    frame_length: int = 1024,
    hop_length: int = 160,
    fill_na: float = 0.0,
    beta_parameters=(2, 18),
    no_trough_prob: float = 1.0,
) -> np.ndarray:
    import librosa

    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < frame_length:
        x = np.pad(x, (0, frame_length - x.size))
    try:
        f0, _, _ = librosa.pyin(
            x,
            fmin=fmin,
            fmax=fmax,
            sr=SR,
            frame_length=frame_length,
            hop_length=hop_length,
            fill_na=fill_na,
            center=True,
        )
        return np.nan_to_num(f0, nan=fill_na).astype(np.float32)
    except Exception:
        logger.exception("librosa.pyin a échoué, retour à une estimation par autcorrélation")
        return _autocorr_f0(x, hop_length=hop_length)


def _autocorr_f0(audio: np.ndarray, hop_length: int = 160, frame_length: int = 1024) -> np.ndarray:
    """Lightweight fallback pitch tracker (normalized autocorrelation)."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < frame_length:
        x = np.pad(x, (0, frame_length - x.size))
    frames = 1 + (len(x) - frame_length) // hop_length
    min_lag = int(SR / F0_MAX)
    max_lag = min(frame_length - 1, int(SR / F0_MIN))
    out = np.zeros(frames, dtype=np.float32)
    window = np.hanning(frame_length).astype(np.float32)
    for i in range(frames):
        frame = x[i * hop_length : i * hop_length + frame_length] * window
        energy = float(np.sqrt(np.mean(frame**2)))
        if energy < 0.003:
            continue
        corr = np.correlate(frame, frame, mode="full")[frame_length - 1 :]
        corr = corr / (corr[0] + 1e-9)
        segment = corr[min_lag : max_lag + 1]
        if segment.size == 0:
            continue
        peak = int(np.argmax(segment))
        value = float(segment[peak])
        if value > 0.45:
            out[i] = SR / float(peak + min_lag)
    return out


def _pm_f0(audio: np.ndarray) -> np.ndarray:
    """Praat-style autocorrelation pitch (parselmouth) with a PYIN fallback."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    try:
        import parselmouth  # type: ignore

        snd = parselmouth.Sound(x, sampling_frequency=SR)
        pitch = snd.to_pitch_ac(
            time_step=WINDOW / SR,
            voicing_threshold=0.6,
            pitch_floor=F0_MIN,
            pitch_ceiling=F0_MAX,
        )
        return np.nan_to_num(pitch.selected_array["frequency"]).astype(np.float32)
    except Exception:
        # librosa.pyin produces 100 Hz frames with center=True; drop the centered edge frames.
        return _pyin_f0(x, fmin=F0_MIN, fmax=F0_MAX, frame_length=1024, hop_length=160)


def _harvest_f0(audio: np.ndarray) -> np.ndarray:
    """Harvest (pyworld): high-quality F0 tracker used by RVC WebUI for singing."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    try:
        import pyworld as pw

        if x.size < 1024:
            x = np.pad(x, (0, 1024 - x.size))
        f0, _times = pw.harvest(
            x.astype(np.float64),
            SR,
            f0_floor=F0_MIN,
            f0_ceil=F0_MAX,
            frame_period=WINDOW / SR * 1000.0,
        )
        f0 = np.asarray(f0, dtype=np.float32)
        # Gate residual noise: frames under -55 dBFS are unvoiced.
        rms = np.sqrt(np.convolve(x.astype(np.float64) ** 2, np.ones(WINDOW) / WINDOW, mode="same"))
        idx = np.clip((_times * SR).astype(np.int64), 0, max(0, len(rms) - 1))
        f0[rms[idx] < 0.002] = 0.0
        return f0
    except Exception:
        logger.warning("pyworld.harvest indisponible, utilisation de PYIN")
        return _pyin_f0(x, frame_length=2048, hop_length=WINDOW, beta_parameters=(2, 18), no_trough_prob=1.0)


def _dio_f0(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    try:
        import pyworld as pw

        if x.size < 1024:
            x = np.pad(x, (0, 1024 - x.size))
        f0, _times = pw.dio(
            x.astype(np.float64),
            SR,
            f0_floor=F0_MIN,
            f0_ceil=F0_MAX,
            frame_period=WINDOW / SR * 1000.0,
        )
        return np.asarray(f0, dtype=np.float32)
    except Exception:
        pass
    if x.size < 1024:
        x = np.pad(x, (0, 1024 - x.size))
    try:
        import librosa

        f0 = librosa.yin(
            x,
            fmin=F0_MIN,
            fmax=F0_MAX,
            sr=SR,
            frame_length=1024,
            hop_length=WINDOW,
            center=True,
        )
        f0 = np.nan_to_num(f0, nan=0.0).astype(np.float32)
        # Silence gate based on frame RMS to avoid YIN noise on unvoiced frames.
        rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=WINDOW, center=True)[0]
        n = min(len(f0), len(rms))
        f0 = f0[:n]
        f0[rms[:n] < 0.004] = 0.0
        return f0
    except Exception:
        return _autocorr_f0(x)


def _crepe_f0(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    try:
        import torchcrepe  # type: ignore

        tensor = torch.from_numpy(x).unsqueeze(0)
        hop = WINDOW
        f0, pd = torchcrepe.predict(
            tensor,
            SR,
            hop_length=hop,
            fmin=F0_MIN,
            fmax=F0_MAX,
            model="full",
            batch_size=512,
            device="cuda" if torch.cuda.is_available() else "cpu",
            return_periodicity=True,
            pad=True,
        )
        periodicity = pd[0].cpu().numpy()
        f0 = f0[0].cpu().numpy()
        f0[periodicity < 0.3] = 0.0
        return f0.astype(np.float32)
    except Exception:
        return _pyin_f0(x, fmin=F0_MIN, fmax=F0_MAX, frame_length=1024, hop_length=WINDOW)


def _fcpe_f0(audio: np.ndarray, device: str = "cpu") -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    try:
        from torchfcpe import spawn_bundled_infer_model  # type: ignore

        fcpe = _FCPE_CACHE.get(device)
        if fcpe is None:
            fcpe = spawn_bundled_infer_model(device)
            _FCPE_CACHE[device] = fcpe
        tensor = torch.from_numpy(x).unsqueeze(0).float().to(device)
        f0 = fcpe.infer(tensor, sr=SR, decoder_mode="local_argmax", threshold=0.006)
        return f0.squeeze().detach().cpu().numpy().astype(np.float32)
    except Exception:
        return _pyin_f0(x, fmin=F0_MIN, fmax=F0_MAX, frame_length=1024, hop_length=WINDOW)


_FCPE_CACHE: dict[str, Any] = {}


def available_f0_methods() -> dict[str, bool]:
    out: dict[str, bool] = {k: True for k in F0_METHODS}
    rm = (Path(RMVPE_DIR) / "rmvpe.pt").is_file()
    out["rmvpe"] = rm
    try:
        import pyworld  # noqa: F401

        out["harvest"] = True
        out["dio"] = True
    except Exception:
        # PYIN fallbacks still work when pyworld is not installed.
        out["harvest"] = True
        out["dio"] = True
    try:
        import parselmouth  # noqa: F401

        out["pm"] = True
    except Exception:
        out["pm"] = True  # PYIN fallback
    try:
        import torchcrepe  # noqa: F401

        out["crepe"] = True
    except Exception:
        out["crepe"] = True  # fallback
    try:
        import torchfcpe  # noqa: F401

        out["fcpe"] = True
    except Exception:
        out["fcpe"] = True  # fallback
    return out


def extract_f0_hz(
    audio: np.ndarray,
    method: str = "rmvpe",
    *,
    device: str | torch.device = "cpu",
    is_half: bool = False,
    pitch_shift: float = 0.0,
) -> np.ndarray:
    """Extract raw F0 in Hz from mono 16 kHz audio (100 frames/second)."""
    method = (method or "rmvpe").lower()
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    n_frames = max(1, len(x) // WINDOW)
    if method == "rmvpe":
        try:
            rmvpe = get_rmvpe(device=device, is_half=is_half)
            f0 = rmvpe.infer_from_audio(x, thred=0.03)
        except FileNotFoundError:
            logger.warning("RMVPE indisponible, utilisation de PM/PYIN")
            f0 = _pm_f0(x)
    elif method == "pm":
        f0 = _pm_f0(x)
    elif method == "harvest":
        f0 = _harvest_f0(x)
    elif method == "dio":
        f0 = _dio_f0(x)
    elif method == "crepe":
        f0 = _crepe_f0(x)
    elif method == "fcpe":
        f0 = _fcpe_f0(x, device=str(device))
    else:
        raise ValueError(f"Méthode F0 inconnue: {method}")
    f0 = np.asarray(f0, dtype=np.float32).reshape(-1)
    if f0.size < n_frames:
        f0 = np.pad(f0, (0, n_frames - f0.size), mode="constant")
    elif f0.size > n_frames:
        f0 = f0[:n_frames]
    if pitch_shift:
        f0 = f0 * (2.0 ** (pitch_shift / 12.0))
    return f0.astype(np.float32)


def postprocess_f0(
    f0: np.ndarray,
    pitch_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill unvoiced gaps, apply semitone shift and quantise to RVC coarse F0.

    Returns ``(coarse_int64, continuous_float32)``.
    """
    f0 = np.asarray(f0, dtype=np.float32).copy()
    if f0.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    voiced = f0 > 0
    if voiced.any() and not voiced.all():
        indices = np.arange(f0.size)
        f0[~voiced] = np.interp(indices[~voiced], indices[voiced], f0[voiced])
    f0 = f0 * (2.0 ** (pitch_shift / 12.0))
    f0 = np.clip(f0, 0.0, 20000.0).astype(np.float32)
    f0bak = f0.copy()
    f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
    mask = f0_mel > 0
    f0_mel[mask] = (f0_mel[mask] - F0_MEL_MIN) * 254.0 / (F0_MEL_MAX - F0_MEL_MIN) + 1.0
    f0_mel[f0_mel <= 1] = 1.0
    f0_mel[f0_mel > 255] = 255.0
    f0_coarse = np.rint(f0_mel).astype(np.int64)
    return f0_coarse, f0bak


def quantize_f0_for_dataset(f0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantise F0 (without pitch shift) for training files."""
    coarse, fine = postprocess_f0(f0, 0.0)
    return coarse.astype(np.int64), fine.astype(np.float32)
