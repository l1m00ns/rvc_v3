"""Audio decoding, encoding, resampling and analysis helpers.

WAV/FLAC/OGG are handled with soundfile. Other containers (MP3, M4A, MP4,
WebM, Opus, ...) are decoded with PyAV. Compressed exports use the FFmpeg
binary bundled with imageio-ffmpeg when available, with PyAV as a fallback.
"""

from __future__ import annotations

import io
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

try:  # PyAV is optional at import time so the module can still load on a partial install.
    import av  # type: ignore

    _HAS_AV = True
except Exception:  # pragma: no cover - exercised only on broken installs
    av = None  # type: ignore
    _HAS_AV = False

try:
    import soxr  # type: ignore

    _HAS_SOXR = True
except Exception:  # pragma: no cover
    soxr = None  # type: ignore
    _HAS_SOXR = False


AUDIO_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".ogg",
    ".opus",
    ".aac",
    ".wma",
    ".mp4",
    ".mkv",
    ".webm",
    ".aiff",
    ".aif",
}
LOSSLESS_FORMATS = {"wav", "flac", "ogg"}
ALL_OUTPUT_FORMATS = ("wav", "flac", "mp3", "m4a", "ogg", "opus")


class AudioError(RuntimeError):
    pass


def ensure_ffmpeg_in_path() -> str | None:
    """Make sure a binary named ``ffmpeg`` is reachable via PATH for subprocess users."""
    exe = get_ffmpeg_exe()
    if not exe:
        return None
    exe_path = Path(exe)
    target_dir = exe_path.parent
    if os.name == "nt" and exe_path.name.lower() != "ffmpeg.exe":
        # Libraries such as pydub call the literal command "ffmpeg".
        bin_dir = Path(__file__).resolve().parent.parent.parent / "assets" / "bin"
        try:
            bin_dir.mkdir(parents=True, exist_ok=True)
            alias = bin_dir / "ffmpeg.exe"
            if not alias.is_file() or alias.stat().st_size != exe_path.stat().st_size:
                shutil.copy2(exe_path, alias)
            target_dir = bin_dir
        except Exception:
            pass
    path_env = os.environ.get("PATH", "")
    parts = path_env.split(os.pathsep) if path_env else []
    if str(target_dir) not in parts:
        os.environ["PATH"] = str(target_dir) + os.pathsep + path_env
    return str(target_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg"))


def get_ffmpeg_exe() -> str | None:
    """Locate a usable FFmpeg binary (project bin, PATH or imageio-ffmpeg)."""
    candidates = []
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    root = Path(__file__).resolve().parent.parent.parent
    candidates.extend(
        [
            root / "assets" / "bin" / exe_name,
            root / "bin" / exe_name,
            root / "ffmpeg" / exe_name,
            root / "ffmpeg.exe",
        ]
    )
    which = shutil.which("ffmpeg")
    if which:
        candidates.append(Path(which))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    return None


def resample_audio(
    audio: np.ndarray, orig_sr: int, target_sr: int
) -> np.ndarray:
    """Resample mono or channel-first audio to *target_sr*."""
    if orig_sr == target_sr:
        return np.ascontiguousarray(audio, dtype=np.float32)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        if _HAS_SOXR:
            out = soxr.resample(arr, orig_sr, target_sr, quality="HQ")
        else:
            out = _scipy_resample(arr, orig_sr, target_sr)
        return np.ascontiguousarray(out, dtype=np.float32)
    channels = [resample_audio(arr[i], orig_sr, target_sr) for i in range(arr.shape[0])]
    if not channels:
        return np.zeros((0, 0), dtype=np.float32)
    return np.ascontiguousarray(np.stack(channels, axis=0), dtype=np.float32)


def _scipy_resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(audio, up, down).astype(np.float32)


def _decode_with_soundfile(file: Any, sr: int, mono: bool) -> np.ndarray | None:
    """Try soundfile; return channel-first float32 or None if unsupported."""
    try:
        if isinstance(file, (bytes, bytearray)):
            data, file_sr = sf.read(io.BytesIO(file), dtype="float32", always_2d=True)
        elif hasattr(file, "read"):
            data, file_sr = sf.read(file, dtype="float32", always_2d=True)
        else:
            data, file_sr = sf.read(str(file), dtype="float32", always_2d=True)
    except Exception:
        return None
    arr = np.ascontiguousarray(data.T, dtype=np.float32)  # (channels, samples)
    if mono:
        arr = arr.mean(axis=0, keepdims=True) if arr.shape[0] > 1 else arr[:1]
    return resample_audio(arr, int(file_sr), int(sr))


def _decode_with_av(file: Any, sr: int, mono: bool) -> np.ndarray | None:
    if not _HAS_AV:
        return None
    close_after = False
    source = file
    container = None
    try:
        if isinstance(file, (bytes, bytearray)):
            source = io.BytesIO(file)
        elif isinstance(file, (str, os.PathLike)):
            source = str(file)
        container = av.open(source, mode="r")  # type: ignore[union-attr]
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(  # type: ignore[union-attr]
            format="fltp", layout="mono" if mono else "stereo", rate=int(sr)
        )
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray()
                if arr.ndim == 1:
                    arr = arr[None, :]
                chunks.append(arr.astype(np.float32, copy=False))
        for out_frame in resampler.resample(None):
            arr = out_frame.to_ndarray()
            if arr.ndim == 1:
                arr = arr[None, :]
            chunks.append(arr.astype(np.float32, copy=False))
        if not chunks:
            return None
        out = np.concatenate(chunks, axis=1).astype(np.float32, copy=False)
        if mono:
            out = out[:1].mean(axis=0, keepdims=True) if out.shape[0] > 0 else out[:1]
        return np.ascontiguousarray(out, dtype=np.float32)
    except Exception:
        return None
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass
        if close_after:
            pass


def _decode_with_ffmpeg(file: Any, sr: int, mono: bool) -> np.ndarray | None:
    ffmpeg = get_ffmpeg_exe()
    if not ffmpeg:
        return None
    tmp_path: str | None = None
    try:
        if isinstance(file, (bytes, bytearray)):
            fd, tmp_path = tempfile.mkstemp(suffix=".audio")
            with os.fdopen(fd, "wb") as handle:
                handle.write(file)
            input_arg = tmp_path
        elif isinstance(file, (str, os.PathLike)):
            input_arg = str(file)
        else:
            return None
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-i",
            input_arg,
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1" if mono else "2",
            "-ar",
            str(int(sr)),
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=600)
        if proc.returncode != 0 or not proc.stdout:
            return None
        arr = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32, copy=True)
        channels = 1 if mono else 2
        usable = len(arr) - (len(arr) % channels)
        arr = arr[:usable].reshape(-1, channels).T
        return np.ascontiguousarray(arr, dtype=np.float32)
    except Exception:
        return None
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_audio(source: Any, sr: int = 16000, mono: bool = True) -> np.ndarray:
    """Decode *source* (path, bytes, or file-like) to float32 audio at *sr*.

    Returns shape ``(n,)`` when *mono* is True, otherwise ``(channels, n)``.
    """
    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float32)
        if arr.ndim == 2 and mono:
            arr = arr.mean(axis=0)
        return np.ascontiguousarray(arr, dtype=np.float32)

    # Fast path: known soundfile-compatible extensions or in-memory WAV bytes.
    ext = ""
    if isinstance(source, (str, os.PathLike)):
        ext = Path(source).suffix.lower()
    if (isinstance(source, (str, os.PathLike)) and ext in {".wav", ".flac", ".ogg", ".aiff", ".aif"}) or (
        not isinstance(source, (str, os.PathLike)) and not _HAS_AV
    ):
        out = _decode_with_soundfile(source, sr, mono)
        if out is not None:
            return _finish(out, mono)

    # In-memory bytes that are WAV/FLAC: try soundfile first (it is quick and exact).
    if isinstance(source, (bytes, bytearray)):
        out = _decode_with_soundfile(source, sr, mono)
        if out is not None:
            return _finish(out, mono)

    if ext in {".wav", ".flac"}:
        out = _decode_with_soundfile(source, sr, mono)
        if out is not None:
            return _finish(out, mono)

    for decoder in (_decode_with_av, _decode_with_soundfile, _decode_with_ffmpeg):
        out = decoder(source, sr, mono)
        if out is not None and out.size > 0:
            return _finish(out, mono)

    raise AudioError("Impossible de décoder le fichier audio (format non pris en charge ou fichier corrompu)")


def _finish(arr: np.ndarray, mono: bool) -> np.ndarray:
    if mono:
        if arr.ndim == 2:
            arr = arr[0] if arr.shape[0] == 1 else arr.mean(axis=0)
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def probe_audio(source: Any) -> dict[str, Any]:
    """Return technical metadata for an audio file, bytes, or path."""
    info: dict[str, Any] = {
        "sample_rate": 0,
        "channels": 0,
        "duration": 0.0,
        "frames": 0,
        "format": "",
        "codec": "",
        "bit_rate": None,
    }
    # Prefer PyAV for rich container metadata.
    if _HAS_AV:
        container = None
        try:
            if isinstance(source, (bytes, bytearray)):
                container = av.open(io.BytesIO(source))  # type: ignore[union-attr]
            elif isinstance(source, (str, os.PathLike)):
                container = av.open(str(source))  # type: ignore[union-attr]
            if container is not None and container.streams.audio:
                stream = container.streams.audio[0]
                info["sample_rate"] = int(stream.codec_context.sample_rate or stream.rate or 0)
                info["channels"] = int(stream.codec_context.channels or 0)
                info["codec"] = str(stream.codec_context.name or "")
                info["format"] = str(container.format.name or "")
                if stream.duration is not None and stream.time_base is not None:
                    info["duration"] = float(stream.duration * stream.time_base)
                elif container.duration is not None:
                    info["duration"] = float(container.duration / 1_000_000.0)
                info["bit_rate"] = int(stream.codec_context.bit_rate or container.bit_rate or 0) or None
                info["frames"] = int(round(info["duration"] * info["sample_rate"])) if info["duration"] else 0
                if info["duration"] and info["sample_rate"]:
                    return info
        except Exception:
            info = {k: (0 if isinstance(v, int) else 0.0 if isinstance(v, float) else v) for k, v in info.items()}
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass

    # Fallback: soundfile
    try:
        target = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
        sf_info = sf.info(target)
        info.update(
            {
                "sample_rate": int(sf_info.samplerate),
                "channels": int(sf_info.channels),
                "frames": int(sf_info.frames),
                "duration": float(sf_info.duration),
                "format": str(sf_info.format or "").lower(),
                "codec": str(sf_info.subtype or ""),
            }
        )
        return info
    except Exception:
        pass

    # Last resort: decode fully at low cost.
    try:
        arr = load_audio(source, sr=16000, mono=False)
        info["channels"] = int(arr.shape[0]) if arr.ndim == 2 else 1
        info["frames"] = int(arr.shape[-1])
        info["duration"] = float(arr.shape[-1] / 16000.0)
        info["sample_rate"] = 16000
        info["format"] = "decoded"
        return info
    except Exception as exc:
        raise AudioError(f"Impossible d'analyser le fichier audio: {exc}") from exc


def waveform_peaks(audio: np.ndarray, points: int = 480) -> list[float]:
    """Downsample a waveform to normalized absolute peaks for UI drawing."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0)
    if arr.size == 0:
        return [0.0] * points
    peak = float(np.max(np.abs(arr))) or 1.0
    n = int(arr.size)
    if n <= points:
        idx = np.linspace(0, n - 1, points).astype(int)
        values = np.abs(arr[idx]) / peak
        return [round(float(v), 4) for v in values]
    edges = np.linspace(0, n, points + 1, dtype=int)
    out = []
    for i in range(points):
        start, end = edges[i], max(edges[i] + 1, edges[i + 1])
        out.append(round(float(np.max(np.abs(arr[start:end])) / peak), 4))
    return out


def audio_stats(audio: np.ndarray, sr: int) -> dict[str, Any]:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0)
    if arr.size == 0:
        return {"duration": 0.0, "peak": 0.0, "rms": 0.0, "clipping": 0}
    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(np.square(arr))))
    return {
        "duration": round(arr.size / float(sr), 3),
        "peak": round(peak, 4),
        "rms": round(rms, 5),
        "clipping": int(np.sum(np.abs(arr) >= 0.999)),
    }


def encode_wav_bytes(audio: np.ndarray, sr: int, subtype: str = "PCM_16") -> bytes:
    arr = np.asarray(audio)
    if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    buf = io.BytesIO()
    sf.write(buf, arr, int(sr), format="WAV", subtype=subtype)
    return buf.getvalue()


def encode_pcm16_bytes(audio: np.ndarray) -> bytes:
    """Convert float or int16 audio to little-endian signed 16-bit PCM."""
    arr = np.asarray(audio)
    if arr.dtype != np.int16:
        arr = np.clip(np.asarray(arr, dtype=np.float32), -1.0, 1.0)
        arr = np.round(arr * 32767.0).astype("<i2")
    else:
        arr = arr.astype("<i2", copy=False)
    return arr.tobytes()


def decode_pcm16_bytes(data: bytes, channels: int = 1) -> np.ndarray:
    arr = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        usable = len(arr) - len(arr) % channels
        arr = arr[:usable].reshape(-1, channels).mean(axis=1)
    return arr


def save_audio(
    path: Path | str,
    audio: np.ndarray,
    sr: int,
    fmt: str | None = None,
    bitrate: str = "192k",
) -> Path:
    """Save float32 or int16 audio to *path*. Supports wav/flac/ogg/mp3/m4a/opus."""
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".") or "wav").lower()
    fmt = {"aac": "m4a", "mp4": "m4a"}.get(fmt, fmt)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio)
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
        arr = arr.T  # soundfile expects (frames, channels)

    if fmt in ("wav", "flac", "ogg"):
        subtype = "PCM_16" if fmt == "wav" else None
        if fmt == "wav":
            sf.write(str(path), arr, int(sr), format="WAV", subtype=subtype)
        elif fmt == "flac":
            sf.write(str(path), arr, int(sr), format="FLAC")
        else:
            sf.write(str(path), arr, int(sr), format="OGG", subtype="VORBIS")
        return path

    wav_bytes = encode_wav_bytes(arr, sr, subtype="FLOAT" if False else "PCM_16")
    ffmpeg = get_ffmpeg_exe()
    if not ffmpeg:
        raise AudioError("FFmpeg est requis pour exporter en MP3/M4A/OPUS")
    codec_map = {
        "mp3": ["-c:a", "libmp3lame", "-b:a", bitrate],
        "m4a": ["-c:a", "aac", "-b:a", bitrate],
        "opus": ["-c:a", "libopus", "-b:a", "128k"],
    }
    codec_args = codec_map.get(fmt)
    if codec_args is None:
        raise AudioError(f"Format de sortie non pris en charge: {fmt}")
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.wav"
        out_path = Path(tmpdir) / f"out.{fmt}"
        in_path.write_bytes(wav_bytes)
        cmd = [ffmpeg, "-y", "-v", "error", "-i", str(in_path), *codec_args, str(out_path)]
        proc = subprocess.run(cmd, capture_output=True, timeout=600)
        if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            raise AudioError(
                "Échec de l'encodage audio: " + proc.stderr.decode("utf-8", errors="replace")[-400:]
            )
        shutil.move(str(out_path), str(path))
    return path


def normalize_peak(audio: np.ndarray, target: float = 0.95) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > target and peak > 0:
        return (arr / (peak / target)).astype(np.float32)
    return arr


def rms_normalize(audio: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(np.square(arr))))
    if rms < 1e-8:
        return arr
    gain = (10 ** (target_db / 20.0)) / rms
    return np.clip(arr * gain, -0.99, 0.99).astype(np.float32)


def mix_at_offset(base: np.ndarray, layer: np.ndarray, offset: int, gain: float = 1.0) -> np.ndarray:
    """Add *layer* into *base* at sample *offset*, growing the buffer if needed."""
    needed = offset + len(layer)
    out = np.zeros(max(len(base), needed), dtype=np.float32)
    out[: len(base)] = base
    out[offset:needed] += layer * gain
    return out


def db_to_amp(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def amp_to_db(amp: float) -> float:
    return float(20.0 * math.log10(max(amp, 1e-9)))
