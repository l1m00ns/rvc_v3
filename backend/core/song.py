"""One-click song voice conversion: UVR separation → RVC vocals → remix."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from backend.config import OUTPUTS_DIR
from backend.core.audio import load_audio, probe_audio, resample_audio, save_audio
from backend.core.errors import JobCancelled
from backend.rvc.inference import ConvertParams, get_engine
from backend.rvc.separator import separate_file

Logger = Callable[[str], None]
Progress = Callable[[float, str], None]
StopCheck = Callable[[], bool]


def convert_song(
    input_path: str | Path,
    params: ConvertParams,
    *,
    job_id: str,
    output_format: str = "wav",
    separation_model: str = "UVR-MDX-NET-Inst_HQ_3.onnx",
    instrumental_gain_db: float = 0.0,
    vocal_gain_db: float = 0.0,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    """Separate a song, convert the lead vocal with RVC and mix it back with the instrumental."""
    t0 = time.time()
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable: {input_path}")
    fmt = (output_format or "wav").lower()
    if fmt not in ("wav", "flac", "mp3", "ogg", "m4a", "opus"):
        fmt = "wav"

    def emit(message: str) -> None:
        if log:
            log(message)

    def report(frac: float, message: str) -> None:
        if progress:
            progress(max(0.0, min(1.0, frac)), message)

    def stop() -> bool:
        return bool(should_stop and should_stop())

    song_dir = OUTPUTS_DIR / "songs" / job_id[:8]
    stems_dir = song_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    emit(f"[Chanson] {input_path.name} · séparation UVR ({separation_model})…")
    report(0.03, "Séparation de la voix et de l'instrumental…")

    sep = separate_file(
        input_path,
        stems_dir,
        model_filename=separation_model,
        output_format="wav",
        log=log,
        progress=lambda f, m: report(0.03 + 0.47 * max(0.0, min(1.0, f)), m),
        should_stop=should_stop,
    )
    stems = sep.get("stems") or []
    vocals_stem = next((s for s in stems if s.get("stem") == "Vocals"), None)
    inst_stem = next((s for s in stems if s.get("stem") == "Instrumental"), None)
    if vocals_stem is None:
        raise RuntimeError("La séparation n'a pas produit de piste vocale exploitable")
    if stop():
        raise JobCancelled()
    emit(
        f"[Chanson] Séparation terminée en {sep.get('elapsed')}s (moteur {sep.get('engine')}) · "
        f"voix={Path(vocals_stem['path']).name} · instrumental={Path(inst_stem['path']).name if inst_stem else 'aucun'}"
    )
    report(0.52, "Conversion de la voix avec le modèle RVC…")

    vocals_info = probe_audio(str(vocals_stem["path"]))
    vocals_sr = int(vocals_info.get("sample_rate") or 44100)
    vocals = load_audio(str(vocals_stem["path"]), sr=vocals_sr, mono=True)
    engine = get_engine("main")
    result = engine.convert(
        vocals,
        params,
        audio_sr=vocals_sr,
        progress_cb=lambda f, m: report(0.52 + 0.34 * max(0.0, min(1.0, f)), m),
    )
    if stop():
        raise JobCancelled()
    conv = np.asarray(result["audio"], dtype=np.float32).reshape(-1)
    target_sr = int(result["sr"])
    metrics = result.get("metrics") or {}
    emit(
        f"[Chanson] Voix convertie · {target_sr} Hz · {len(conv) / target_sr:.2f}s · "
        f"synthèse {metrics.get('synth_time', '?')}s · RTF {metrics.get('rtf', '?')}"
    )
    report(0.88, "Mixage voix + instrumental…")

    inst_data: np.ndarray | None = None
    if inst_stem is not None and Path(inst_stem["path"]).is_file():
        inst_info = probe_audio(str(inst_stem["path"]))
        inst_sr = int(inst_info.get("sample_rate") or target_sr)
        raw = load_audio(str(inst_stem["path"]), sr=inst_sr, mono=False)
        if raw.ndim == 1:
            raw = raw[None, :]
        chans = []
        for c in range(raw.shape[0]):
            ch = raw[c].astype(np.float32)
            if inst_sr != target_sr:
                ch = resample_audio(ch, inst_sr, target_sr).astype(np.float32)
            chans.append(ch)
        inst_data = np.stack(chans, axis=0)
    inst_gain = float(10.0 ** (instrumental_gain_db / 20.0))
    voc_gain = float(10.0 ** (vocal_gain_db / 20.0))
    n_out = int(conv.size)
    if inst_data is not None:
        n_out = max(n_out, int(inst_data.shape[1]))
    vocals_padded = np.zeros(n_out, dtype=np.float32)
    vocals_padded[: conv.size] = conv * voc_gain
    channels = inst_data.shape[0] if inst_data is not None else 1
    mix = np.zeros((channels, n_out), dtype=np.float32)
    if inst_data is not None:
        inst_p = np.zeros((channels, n_out), dtype=np.float32)
        inst_p[:, : inst_data.shape[1]] = inst_data * inst_gain
        mix += inst_p
    for c in range(channels):
        mix[c] += vocals_padded
    # Gentle peak control before encoding.
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.98:
        mix = mix / peak * 0.98
    mix = np.clip(mix, -1.0, 1.0).astype(np.float32)
    song_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"{input_path.stem}_rvc_{Path(params.model_path).stem}_{job_id[:6]}.{fmt}"
    out_path = song_dir / out_name
    data_out = mix[0] if channels == 1 else mix
    save_audio(out_path, data_out, target_sr, fmt=fmt)
    elapsed = round(time.time() - t0, 2)
    emit(
        f"[Chanson] Mix prêt: {out_name} · {target_sr} Hz · {n_out / target_sr:.2f}s · "
        f"{channels} canal(aux) · {elapsed}s"
    )
    report(1.0, "Chanson convertie")
    return {
        "filename": out_name,
        "path": str(out_path),
        "sr": target_sr,
        "channels": channels,
        "duration": round(n_out / target_sr, 3),
        "size_bytes": out_path.stat().st_size,
        "format": fmt,
        "elapsed": elapsed,
        "separation": {
            "engine": sep.get("engine"),
            "model": separation_model,
            "vocals_path": str(vocals_stem["path"]),
            "instrumental_path": str(inst_stem["path"]) if inst_stem else None,
        },
        "metrics": metrics,
        "instrumental_gain_db": instrumental_gain_db,
        "vocal_gain_db": vocal_gain_db,
    }
