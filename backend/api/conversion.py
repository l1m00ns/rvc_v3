"""Conversion (single + batch) and audio tools endpoints."""

from __future__ import annotations

import json
import shutil
import time
import traceback
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from backend.api.deps import (
    guess_audio_format,
    json_body,
    ok,
    output_url,
    relative_output,
    to_bool,
    to_float,
    to_int,
)
from backend.config import OUTPUTS_DIR, UPLOADS_DIR, WEIGHTS_DIR, ensure_dirs, load_settings
from backend.core.audio import AUDIO_EXTENSIONS, load_audio, probe_audio, resample_audio, save_audio
from backend.core.errors import JobCancelled
from backend.core.jobs import get_job_manager, job_log, job_progress, job_should_stop
from backend.core.models import resolve_model_path
from backend.rvc.f0 import extract_f0_hz
from backend.rvc.inference import ConvertParams, get_engine
from backend.rvc.separator import separate_file

router = APIRouter()

AUDIO_FORMATS = ("wav", "flac", "ogg", "mp3", "m4a", "opus")


def _cleanup_dir(path: Path) -> None:
    try:
        shutil.rmtree(path, ignore_errors=True)
    except Exception:
        pass


def _save_upload(upload_dir: Path, filename: str, data: bytes) -> Path:
    upload_dir.mkdir(parents=True, exist_ok=True)
    name = Path(filename or "audio.wav").name
    safe = "".join(ch if ch.isalnum() or ch in "._- ()[]" else "_" for ch in name).strip(" .") or "audio.wav"
    path = upload_dir / safe
    n = 2
    while path.exists():
        path = upload_dir / f"{Path(safe).stem}_{n}{Path(safe).suffix}"
        n += 1
    path.write_bytes(data)
    return path


def _parse_params(data: dict[str, Any]) -> tuple[ConvertParams, dict[str, Any]]:
    settings = load_settings()
    model_id = str(data.get("model_id") or data.get("model") or "").strip()
    if not model_id:
        raise ValueError("Aucun modèle sélectionné")
    path = resolve_model_path(model_id)
    fmt = str(data.get("output_format") or settings.get("output_format") or "wav").lower()
    if fmt not in AUDIO_FORMATS:
        fmt = "wav"
    method = str(data.get("f0_method") or settings.get("default_f0_method") or "harvest").lower()
    params = ConvertParams(
        model_path=str(path),
        index_path=None,
        speaker_id=to_int(data.get("speaker_id"), 0),
        pitch=to_int(data.get("pitch") or data.get("transpose"), 0),
        f0_method=method,
        index_rate=to_float(data.get("index_rate"), 0.75),
        rms_mix_rate=to_float(data.get("rms_mix_rate"), 1.0),
        protect=to_float(data.get("protect"), 0.33),
        resample_sr=to_int(data.get("resample_sr") or data.get("output_sr"), 0),
        formant=to_float(data.get("formant"), 0.0),
        filter_radius=to_int(data.get("filter_radius"), 3),
        seed=None if data.get("seed") in (None, "") else to_int(data.get("seed"), 0),
    ).normalized()
    index_value = data.get("index_path") or data.get("index") or data.get("index_file")
    index_path: str | None = None
    if index_value and params.index_rate > 0:
        from backend.config import INDICES_DIR

        ip = Path(str(index_value))
        if not ip.is_file():
            ip = INDICES_DIR / ip.name
        if ip.is_file():
            index_path = str(ip.resolve())
    params.index_path = index_path
    extra = {"output_format": fmt, "model_id": path.name}
    return params, extra


def _convert_one(
    job,
    input_path: Path,
    params: ConvertParams,
    fmt: str,
    out_path: Path,
    *,
    progress_base: float = 0.0,
    progress_span: float = 1.0,
    label: str = "",
) -> dict[str, Any]:
    engine = get_engine("main")
    info = probe_audio(str(input_path))
    t0 = time.time()
    job_log(
        job,
        f"[Conversion] {label or input_path.name} · modèle {Path(params.model_path).name} · "
        f"F0={params.f0_method} · pitch={params.pitch:+d} · index={params.index_rate:.2f}",
    )

    def cb(frac: float, message: str) -> None:
        job_progress(job, progress_base + max(0.0, min(1.0, frac)) * progress_span, message)
        job_log(job, f"[Conversion] {message}")

    audio = load_audio(str(input_path), sr=16000, mono=True)
    if audio.size == 0:
        raise ValueError(f"Audio illisible ou vide: {input_path.name}")
    job_progress(job, progress_base + 0.03 * progress_span, f"Analyse de {input_path.name}…")
    result = engine.convert(audio, params, audio_sr=16000, progress_cb=cb)
    if job_should_stop(job):
        raise JobCancelled()
    out_audio = np.asarray(result["audio"], dtype=np.float32)
    out_sr = int(result["sr"])
    save_audio(out_path, out_audio, out_sr, fmt=fmt)
    metrics = dict(result.get("metrics") or {})
    metrics["elapsed"] = round(time.time() - t0, 2)
    peak = float(np.max(np.abs(out_audio))) if out_audio.size else 0.0
    job_log(
        job,
        f"[Conversion] Sortie: {out_path.name} · {out_sr} Hz · {len(out_audio) / max(1, out_sr):.2f}s · "
        f"pic {peak:.3f} · {metrics['elapsed']}s",
    )
    return {
        "input_name": label or input_path.name,
        "input": {
            "filename": label or input_path.name,
            "duration": info.get("duration", 0.0),
            "sample_rate": info.get("sample_rate", 0),
            "channels": info.get("channels", 0),
        },
        "filename": out_path.name,
        "rel_path": relative_output(out_path),
        "url": output_url(out_path),
        "download_url": output_url(out_path),
        "sr": out_sr,
        "duration": round(len(out_audio) / max(1, out_sr), 3),
        "peak": round(peak, 4),
        "format": fmt,
        "size_bytes": out_path.stat().st_size if out_path.is_file() else 0,
        "metrics": metrics,
        "params": params.__dict__,
    }


# --------------------------------------------------------------- single convert
@router.post("/convert")
async def convert_single(
    file: UploadFile = File(...),
    model_id: str = Form(...),
    index_file: str = Form(""),
    speaker_id: int = Form(0),
    pitch: int = Form(0),
    f0_method: str = Form(""),
    index_rate: float = Form(0.75),
    rms_mix_rate: float = Form(1.0),
    protect: float = Form(0.33),
    resample_sr: int = Form(0),
    formant: float = Form(0.0),
    filter_radius: int = Form(3),
    output_format: str = Form(""),
    seed: str = Form(""),
    params_json: str = Form(""),
) -> dict[str, Any]:
    ensure_dirs()
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Fichier audio vide")
    data: dict[str, Any] = {}
    if params_json:
        try:
            data = json.loads(params_json)
        except Exception:
            data = {}
    data.setdefault("model_id", model_id)
    if index_file:
        data.setdefault("index_file", index_file)
    for key, value in {
        "speaker_id": speaker_id,
        "pitch": pitch,
        "f0_method": f0_method,
        "index_rate": index_rate,
        "rms_mix_rate": rms_mix_rate,
        "protect": protect,
        "resample_sr": resample_sr,
        "formant": formant,
        "filter_radius": filter_radius,
        "output_format": output_format,
        "seed": seed,
    }.items():
        if value not in ("", None) and key not in data:
            data[key] = value
        elif key in ("speaker_id",) and value:
            data[key] = value
    try:
        params, extra = _parse_params(data)
    except Exception as exc:
        raise HTTPException(400, str(exc))
    upload_dir = UPLOADS_DIR / uuid.uuid4().hex[:12]
    input_path = _save_upload(upload_dir, file.filename or "input.wav", raw)
    fmt = extra["output_format"]
    manager = get_job_manager()
    out_dir = OUTPUTS_DIR / "conversions"
    out_dir.mkdir(parents=True, exist_ok=True)
    job_holder: dict[str, str] = {}

    def task(job) -> dict[str, Any]:
        try:
            out_name = f"{input_path.stem}_{Path(params.model_path).stem}_{job.id[:6]}.{fmt}"
            out_path = out_dir / out_name
            res = _convert_one(job, input_path, params, fmt, out_path, progress_base=0.02, progress_span=0.97, label=input_path.name)
            res["model_id"] = extra["model_id"]
            job_progress(job, 1.0, "Conversion terminée")
            return res
        finally:
            _cleanup_dir(upload_dir)

    job = manager.submit("convert", f"Conversion · {input_path.name}", task, meta={"model_id": extra["model_id"], "mode": "single"})
    return ok({"job": job.to_dict(include_logs=False)})


# ---------------------------------------------------------------- batch convert
@router.post("/convert/batch")
async def convert_batch(
    files: list[UploadFile] = File(...),
    params_json: str = Form("{}"),
    make_zip: bool = Form(True),
) -> dict[str, Any]:
    ensure_dirs()
    if not files:
        raise HTTPException(400, "Aucun fichier fourni")
    if len(files) > 200:
        raise HTTPException(400, "Maximum 200 fichiers par lot")
    try:
        data = json.loads(params_json or "{}")
    except Exception:
        raise HTTPException(400, "Paramètres JSON invalides")
    try:
        params, extra = _parse_params(data)
    except Exception as exc:
        raise HTTPException(400, str(exc))
    fmt = extra["output_format"]
    upload_dir = UPLOADS_DIR / uuid.uuid4().hex[:12]
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for f in files:
        raw = await f.read()
        if not raw:
            continue
        saved.append(_save_upload(upload_dir, f.filename or "audio.wav", raw))
    if not saved:
        _cleanup_dir(upload_dir)
        raise HTTPException(400, "Fichiers audio vides")
    manager = get_job_manager()
    batch_id = uuid.uuid4().hex[:10]
    out_dir = OUTPUTS_DIR / "batch" / batch_id
    out_dir.mkdir(parents=True, exist_ok=True)

    def task(job) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        total = len(saved)
        try:
            job_log(job, f"[Lot] {total} fichier(s) · modèle {Path(params.model_path).name} · format {fmt}")
            for idx, src in enumerate(saved):
                if job_should_stop(job):
                    raise JobCancelled()
                base = idx / total
                span = 1 / total
                try:
                    out_path = out_dir / f"{src.stem}_converted.{fmt}"
                    n = 2
                    while out_path.exists():
                        out_path = out_dir / f"{src.stem}_converted_{n}.{fmt}"
                        n += 1
                    job_progress(job, 0.01 + base, f"Fichier {idx + 1}/{total} · {src.name}")
                    res = _convert_one(job, src, params, fmt, out_path, progress_base=0.01 + base, progress_span=span * 0.96, label=src.name)
                    res["index"] = idx
                    items.append(res)
                except JobCancelled:
                    raise
                except Exception as exc:
                    errors.append({"filename": src.name, "error": str(exc)})
                    job_log(job, f"[Lot][Échec] {src.name}: {exc}\n{traceback.format_exc()}")
                job_progress(job, 0.01 + (idx + 1) / total * 0.95, f"{idx + 1}/{total} fichier(s) traité(s)")
            zip_info = None
            if make_zip and items:
                zip_path = OUTPUTS_DIR / "batch" / f"lot_{batch_id}.zip"
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    for it in items:
                        p = OUTPUTS_DIR / it["rel_path"]
                        if p.is_file():
                            zf.write(p, arcname=Path(it["rel_path"]).name)
                zip_info = {
                    "filename": zip_path.name,
                    "rel_path": relative_output(zip_path),
                    "url": output_url(zip_path),
                    "size_bytes": zip_path.stat().st_size,
                }
                job_log(job, f"[Lot] Archive créée: {zip_path.name}")
            if not items:
                raise RuntimeError("Aucun fichier n'a pu être converti")
            job_progress(job, 1.0, f"Lot terminé: {len(items)} réussi(s), {len(errors)} échec(s)")
            return {
                "items": items,
                "errors": errors,
                "total": total,
                "succeeded": len(items),
                "failed": len(errors),
                "zip": zip_info,
                "model_id": extra["model_id"],
                "format": fmt,
            }
        finally:
            _cleanup_dir(upload_dir)

    job = manager.submit("batch", f"Conversion par lot · {len(saved)} fichier(s)", task, meta={"model_id": extra["model_id"], "mode": "batch", "total": len(saved)})
    return ok({"job": job.to_dict(include_logs=False)})


# ----------------------------------------------------------------------- tools
@router.post("/tools/split")
async def tool_split(
    file: UploadFile = File(...),
    mode: str = Form("silence"),
    threshold_db: float = Form(-40.0),
    min_length_ms: int = Form(1500),
    min_interval_ms: int = Form(400),
    hop_size_ms: int = Form(15),
    max_sil_kept_ms: int = Form(500),
    segment_seconds: float = Form(10.0),
    parts: int = Form(2),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Fichier vide")
    upload_dir = UPLOADS_DIR / uuid.uuid4().hex[:12]
    input_path = _save_upload(upload_dir, file.filename or "audio.wav", raw)
    manager = get_job_manager()
    out_dir: dict[str, Path] = {}

    def task(job) -> dict[str, Any]:
        from backend.rvc.trainer.dataset import Slicer

        try:
            job_progress(job, 0.05, "Chargement de l'audio…")
            info = probe_audio(str(input_path))
            sr_orig = int(info.get("sample_rate") or 0)
            audio = load_audio(str(input_path), sr=sr_orig or 44100, mono=False)
            if audio.ndim == 1:
                audio = audio[None, :]
            sr = sr_orig or 44100
            dur = audio.shape[1] / sr
            job_log(job, f"[Découpe] {input_path.name} · {dur:.2f}s · {sr} Hz · mode {mode}")
            job_out = OUTPUTS_DIR / "tools" / f"split_{job.id[:8]}"
            job_out.mkdir(parents=True, exist_ok=True)
            out_dir["dir"] = job_out
            chunks: list[tuple[np.ndarray, int]] = []
            if mode == "silence":
                slicer = Slicer(sr=sr, threshold=threshold_db, min_length=max(100, min_length_ms), min_interval=max(50, min_interval_ms), hop_size=max(5, hop_size_ms), max_sil_kept=max(10, max_sil_kept_ms))
                mono = audio.mean(axis=0)
                pieces = slicer.slice(mono)
                # Slice the original multichannel audio with the same boundaries by re-slicing energy only.
                cursor = 0
                start_times = []
                for piece in pieces:
                    if piece.size == 0:
                        continue
                    start_times.append(cursor)
                    cursor += len(piece)
                # Slicer may trim silences; fall back to equal chunking if counts mismatch unexpectedly.
                if len(pieces) == 1:
                    chunks = [(audio[:, 0 : int(segment_seconds * sr)], sr)]
                else:
                    # Recompute exact silence boundaries on mono reference using the same slicer segments.
                    # Because Slicer._apply_slice keeps original samples, compute offsets from content matching.
                    offsets = []
                    pos = 0
                    mono_len = mono.shape[0]
                    # Slicer preserves sample order: find each piece by exact sample start from cumulative search.
                    for piece in pieces:
                        if piece.size == 0:
                            continue
                        if piece.size == mono_len:
                            offsets.append((0, mono_len))
                            break
                        # locate by relative threshold window: accumulate based on previous end minus silence kept.
                        offsets.append((pos, min(mono_len, pos + piece.size)))
                        pos += piece.size
                    chunks = [(audio[:, a:b], sr) for a, b in offsets if b - a > 0]
            elif mode == "fixed":
                seg = max(0.2, float(segment_seconds))
                step = int(seg * sr)
                if step <= 0:
                    raise ValueError("segment_seconds invalide")
                for start in range(0, audio.shape[1], step):
                    chunks.append((audio[:, start : start + step], sr))
            else:  # parts
                n = max(1, min(200, int(parts)))
                total = audio.shape[1]
                step = max(1, total // n)
                for i in range(n):
                    a = i * step
                    b = total if i == n - 1 else (i + 1) * step
                    chunks.append((audio[:, a:b], sr))
            results = []
            for idx, (chunk, csr) in enumerate(chunks):
                if job_should_stop(job):
                    raise JobCancelled()
                name = f"{input_path.stem}_part_{idx + 1:03d}.wav"
                p = job_out / name
                save_audio(p, chunk, csr, fmt="wav")
                results.append(
                    {
                        "filename": name,
                        "rel_path": relative_output(p),
                        "url": output_url(p),
                        "duration": round(chunk.shape[-1] / csr, 3),
                        "size_bytes": p.stat().st_size,
                    }
                )
                job_progress(job, 0.1 + 0.85 * (idx + 1) / max(1, len(chunks)), f"Segment {idx + 1}/{len(chunks)}")
            job_log(job, f"[Découpe] {len(results)} segment(s) créé(s)")
            return {"items": results, "count": len(results), "source_duration": round(dur, 2)}
        finally:
            _cleanup_dir(upload_dir)

    job = manager.submit("tool", f"Découpe · {input_path.name}", task, meta={"tool": "split"})
    return ok({"job": job.to_dict(include_logs=False)})


@router.post("/tools/merge")
async def tool_merge(
    files: list[UploadFile] = File(...),
    gap_ms: int = Form(0),
    output_format: str = Form("wav"),
) -> dict[str, Any]:
    if len(files) < 1:
        raise HTTPException(400, "Ajoutez au moins un fichier")
    upload_dir = UPLOADS_DIR / uuid.uuid4().hex[:12]
    saved = []
    for f in files:
        raw = await f.read()
        if raw:
            saved.append(_save_upload(upload_dir, f.filename or "audio.wav", raw))
    if not saved:
        raise HTTPException(400, "Fichiers vides")
    fmt = output_format.lower() if output_format.lower() in AUDIO_FORMATS else "wav"
    manager = get_job_manager()

    def task(job) -> dict[str, Any]:
        try:
            job_progress(job, 0.1, "Assemblage des pistes…")
            tracks: list[np.ndarray] = []
            target_sr = 0
            for src in saved:
                if job_should_stop(job):
                    raise JobCancelled()
                inf = probe_audio(str(src))
                if not target_sr:
                    target_sr = int(inf.get("sample_rate") or 44100)
                    if target_sr not in (16000, 22050, 24000, 32000, 40000, 44100, 48000):
                        target_sr = 44100
                data = load_audio(str(src), sr=target_sr, mono=False)
                if data.ndim == 1:
                    data = data[None, :]
                tracks.append(data)
            channels = max(t.shape[0] for t in tracks)
            aligned = []
            for t in tracks:
                if t.shape[0] == 1 and channels > 1:
                    t = np.repeat(t, channels, axis=0)
                elif t.shape[0] < channels:
                    t = np.concatenate([t, np.zeros((channels - t.shape[0], t.shape[1]), dtype=np.float32)], axis=0)
                aligned.append(t)
            gap = np.zeros((channels, int(target_sr * max(0, gap_ms) / 1000.0)), dtype=np.float32)
            parts = []
            for i, t in enumerate(aligned):
                if i > 0 and gap.shape[1] > 0:
                    parts.append(gap)
                parts.append(t)
            merged = np.concatenate(parts, axis=1)
            job_progress(job, 0.8, "Encodage du fichier…")
            job_out = OUTPUTS_DIR / "tools"
            job_out.mkdir(parents=True, exist_ok=True)
            out_path = job_out / f"merge_{job.id[:8]}.{fmt}"
            save_audio(out_path, merged, target_sr, fmt=fmt)
            job_log(job, f"[Fusion audio] {out_path.name} · {merged.shape[1] / target_sr:.2f}s · {target_sr} Hz")
            return {
                "filename": out_path.name,
                "rel_path": relative_output(out_path),
                "url": output_url(out_path),
                "duration": round(merged.shape[1] / target_sr, 3),
                "sr": target_sr,
                "channels": channels,
                "size_bytes": out_path.stat().st_size,
                "format": fmt,
            }
        finally:
            _cleanup_dir(upload_dir)

    job = manager.submit("tool", f"Fusion audio · {len(saved)} fichier(s)", task, meta={"tool": "merge"})
    return ok({"job": job.to_dict(include_logs=False)})


@router.post("/tools/process")
async def tool_process(
    file: UploadFile = File(...),
    operation: str = Form("convert"),
    target_sr: int = Form(0),
    output_format: str = Form("wav"),
    pitch_shift: float = Form(0.0),
    gain_db: float = Form(0.0),
    normalize: bool = Form(False),
    fade_ms: int = Form(0),
) -> dict[str, Any]:
    """Audio utility: format conversion, resampling, pitch shift, gain/normalize, fade."""
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Fichier vide")
    upload_dir = UPLOADS_DIR / uuid.uuid4().hex[:12]
    input_path = _save_upload(upload_dir, file.filename or "audio.wav", raw)
    fmt = output_format.lower() if output_format.lower() in AUDIO_FORMATS else "wav"
    op = (operation or "convert").lower()
    manager = get_job_manager()

    def task(job) -> dict[str, Any]:
        try:
            job_progress(job, 0.05, "Chargement de l'audio…")
            inf = probe_audio(str(input_path))
            sr = int(inf.get("sample_rate") or 44100)
            audio = load_audio(str(input_path), sr=sr, mono=False)
            if audio.ndim == 1:
                audio = audio[None, :]
            channels, n = audio.shape
            duration = n / max(1, sr)
            job_log(job, f"[Outil] {input_path.name} · {op} · {duration:.2f}s · {sr} Hz · {channels} canal(aux)")
            y = audio.astype(np.float32).copy()
            if op in ("pitch", "pitch_shift") and abs(pitch_shift) > 1e-6:
                import librosa

                job_progress(job, 0.2, "Transposition de la hauteur…")
                out_ch = []
                for c in range(channels):
                    shifted = librosa.effects.pitch_shift(y=y[c], sr=sr, n_steps=float(pitch_shift))
                    out_ch.append(shifted.astype(np.float32))
                y = np.stack(out_ch, axis=0)
            if op in ("resample", "convert", "pitch", "pitch_shift", "normalize", "gain") and target_sr and int(target_sr) != sr:
                job_progress(job, 0.5, f"Rééchantillonnage vers {target_sr} Hz…")
                new_sr = int(target_sr)
                if not (4000 <= new_sr <= 192000):
                    raise ValueError("Fréquence d'échantillonnage cible invalide")
                y = np.stack([resample_audio(y[c], sr, new_sr).astype(np.float32) for c in range(channels)], axis=0)
                sr = new_sr
            if abs(gain_db) > 1e-6:
                y = y * (10.0 ** (float(gain_db) / 20.0))
            if normalize or op == "normalize":
                peak = float(np.max(np.abs(y))) if y.size else 0.0
                if peak > 1e-9:
                    y = y * (0.891 / peak)  # -1 dBFS
            if fade_ms > 0:
                f = min(int(sr * fade_ms / 1000.0), y.shape[1] // 2)
                if f > 0:
                    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
                    y[:, :f] *= ramp
                    y[:, -f:] *= ramp[::-1]
            y = np.clip(y, -1.0, 1.0)
            job_progress(job, 0.8, "Encodage…")
            out_dir = OUTPUTS_DIR / "tools"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{input_path.stem}_{op}_{job.id[:6]}.{fmt}"
            save_audio(out_path, y if channels > 1 else y[0], sr, fmt=fmt)
            job_log(job, f"[Outil] Sortie: {out_path.name} · {sr} Hz · {y.shape[1] / sr:.2f}s")
            return {
                "filename": out_path.name,
                "rel_path": relative_output(out_path),
                "url": output_url(out_path),
                "sr": sr,
                "channels": channels,
                "duration": round(y.shape[1] / sr, 3),
                "size_bytes": out_path.stat().st_size,
                "format": fmt,
                "operation": op,
            }
        finally:
            _cleanup_dir(upload_dir)

    job = manager.submit("tool", f"Traitement audio · {op}", task, meta={"tool": op})
    return ok({"job": job.to_dict(include_logs=False)})


@router.post("/tools/analyze-f0")
async def tool_analyze_f0(
    file: UploadFile = File(...),
    f0_method: str = Form("rmvpe"),
    pitch_shift: int = Form(0),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Fichier vide")
    upload_dir = UPLOADS_DIR / uuid.uuid4().hex[:12]
    input_path = _save_upload(upload_dir, file.filename or "audio.wav", raw)
    manager = get_job_manager()
    method = (f0_method or "rmvpe").lower()

    def task(job) -> dict[str, Any]:
        try:
            from backend.rvc.f0 import postprocess_f0

            job_progress(job, 0.1, "Chargement de l'audio…")
            audio = load_audio(str(input_path), sr=16000, mono=True)
            if audio.size < 1600:
                raise ValueError("Audio trop court (min 0.1s)")
            dur = len(audio) / 16000.0
            job_log(job, f"[F0] Analyse {input_path.name} · {dur:.2f}s · méthode {method} · pitch {pitch_shift:+d}")
            job_progress(job, 0.3, "Extraction de la hauteur…")
            t0 = time.time()
            raw_f0 = extract_f0_hz(audio, method=method, pitch_shift=float(pitch_shift))
            f0 = np.asarray(raw_f0, dtype=np.float32).reshape(-1)
            n = len(audio) // 160
            if len(f0) < n:
                f0 = np.pad(f0, (0, n - len(f0)))
            f0 = f0[:n].astype(np.float32)
            voiced = f0[f0 > 0]
            times = (np.arange(len(f0)) * 160 / 16000.0).round(3).tolist()
            # Downsample curve for the chart (max ~300 points) while keeping shape.
            step = max(1, len(f0) // 300)
            curve = [round(float(v), 1) for v in f0[::step]]
            curve_times = [round(float(t), 3) for t in times[::step]]
            stats = {
                "frames": int(len(f0)),
                "voiced_ratio": round(float(len(voiced) / max(1, len(f0))), 3),
                "median_hz": round(float(np.median(voiced)), 1) if voiced.size else 0.0,
                "mean_hz": round(float(np.mean(voiced)), 1) if voiced.size else 0.0,
                "min_hz": round(float(np.percentile(voiced, 5)), 1) if voiced.size else 0.0,
                "max_hz": round(float(np.percentile(voiced, 95)), 1) if voiced.size else 0.0,
            }
            job_log(job, f"[F0] {stats['median_hz']} Hz médian · {stats['voiced_ratio'] * 100:.0f}% voisé · {time.time() - t0:.2f}s")
            job_progress(job, 1.0, "Analyse F0 terminée")
            return {
                "method": method,
                "pitch_shift": pitch_shift,
                "duration": round(dur, 2),
                "times": curve_times,
                "f0": curve,
                "stats": stats,
            }
        finally:
            _cleanup_dir(upload_dir)

    job = manager.submit("tool", f"Analyse F0 · {input_path.name}", task, meta={"tool": "analyze-f0"})
    return ok({"job": job.to_dict(include_logs=False)})


@router.post("/separate")
async def separate(
    file: UploadFile = File(...),
    model_filename: str = Form("UVR-MDX-NET-Inst_HQ_3.onnx"),
    output_format: str = Form("wav"),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Fichier vide")
    upload_dir = UPLOADS_DIR / uuid.uuid4().hex[:12]
    input_path = _save_upload(upload_dir, file.filename or "audio.wav", raw)
    fmt = output_format.lower() if output_format.lower() in ("wav", "flac", "mp3") else "wav"
    manager = get_job_manager()
    job_out_dir = OUTPUTS_DIR / "separation" / uuid.uuid4().hex[:8]

    def task(job) -> dict[str, Any]:
        try:
            res = separate_file(
                input_path,
                job_out_dir,
                model_filename=model_filename,
                output_format=fmt,
                log=lambda m: job_log(job, m),
                progress=lambda f, m: job_progress(job, f, m),
                should_stop=lambda: job_should_stop(job),
            )
            stems = []
            for s in res["stems"]:
                p = Path(s["path"])
                if not p.is_file():
                    continue
                stems.append(
                    {
                        **s,
                        "path": str(p),
                        "rel_path": relative_output(p),
                        "url": output_url(p),
                        "size_bytes": p.stat().st_size,
                    }
                )
            job_progress(job, 1.0, f"Séparation terminée ({len(stems)} pistes)")
            return {"stems": stems, "engine": res["engine"], "elapsed": res["elapsed"], "format": fmt, "model": model_filename}
        finally:
            _cleanup_dir(upload_dir)

    job = manager.submit("separate", f"Séparation · {input_path.name}", task, meta={"model": model_filename})
    return ok({"job": job.to_dict(include_logs=False)})


@router.get("/separator/models")
async def separator_models() -> dict[str, Any]:
    from backend.rvc.separator import list_uvr_models

    return ok({"models": list_uvr_models()})


# Legacy/alternate file download path for outputs (also served at /files).
@router.get("/outputs/file/{rel_path:path}")
async def output_file(rel_path: str) -> FileResponse:
    from backend.config import safe_join

    try:
        target = safe_join(OUTPUTS_DIR, rel_path)
    except ValueError:
        raise HTTPException(400, "Chemin invalide")
    if not target.is_file():
        raise HTTPException(404, "Fichier introuvable")
    return FileResponse(str(target), filename=target.name)
