"""Extended features API: dependencies, VB-CABLE, song conversion, camera, smart imports."""

from __future__ import annotations

import asyncio
import shutil
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect

from backend.api.deps import json_body, ok, output_url, relative_output
from backend.config import OUTPUTS_DIR, UPLOADS_DIR
from backend.core import assets as assets_mod
from backend.core import camera as camera_mod
from backend.core import deps as deps_mod
from backend.core import models as models_mod
from backend.core import virtual_audio as va_mod
from backend.core.jobs import get_job_manager, job_log, job_progress, job_should_stop

router = APIRouter()
ws_router = APIRouter()


def _cleanup(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


# ------------------------------------------------------------ dependencies
@router.get("/deps")
async def list_deps() -> dict[str, Any]:
    checks = deps_mod.check_all()
    return ok({"deps": checks, "missing": [d for d in checks if not d["installed"] and not d["optional"]]})


@router.post("/deps/install")
async def install_deps(request: Request) -> dict[str, Any]:
    data = await json_body(request)
    raw = data.get("features") or ([data.get("feature")] if data.get("feature") else [])
    features: list[str] = []
    for f in raw if isinstance(raw, list) else [raw]:
        fid = str(f or "").strip().lower()
        if fid and fid not in features:
            features.append(fid)
    if not features:
        raise HTTPException(400, "Aucune fonctionnalité à installer")
    unknown = [f for f in features if f not in deps_mod.FEATURES]
    if unknown:
        raise HTTPException(400, f"Fonctionnalité inconnue: {', '.join(unknown)}")
    manager = get_job_manager()
    active = manager.active_for("deps_features", ",".join(sorted(features)))
    if active:
        return ok({"job": active.to_dict(include_logs=False)})

    def task(job) -> dict[str, Any]:
        results = []
        n = len(features)
        for idx, fid in enumerate(features):
            label = deps_mod.FEATURES[fid]["label"]
            job_log(job, f"[Dépendances] {label} ({idx + 1}/{n})…")
            res = deps_mod.install_feature(
                fid,
                log=lambda m: job_log(job, m),
                progress=lambda f, m, i=idx: job_progress(job, (i + max(0.0, min(1.0, f))) / n, m),
                should_stop=lambda: job_should_stop(job),
            )
            results.append(res)
        return {"results": results, "features": features}

    job = manager.submit("deps", f"Dépendances · {', '.join(features)}", task, meta={"deps_features": ",".join(sorted(features))})
    return ok({"job": job.to_dict(include_logs=False)})


# ------------------------------------------------------------ virtual audio
@router.get("/virtual-audio/status")
async def virtual_audio_status() -> dict[str, Any]:
    try:
        data = await asyncio.to_thread(va_mod.status)
    except Exception as exc:
        raise HTTPException(500, f"Impossible de lire les périphériques audio: {exc}")
    return ok(data)


@router.get("/virtual-audio/devices")
async def virtual_audio_devices() -> dict[str, Any]:
    try:
        devices = await asyncio.to_thread(va_mod.list_sound_devices)
    except Exception as exc:
        raise HTTPException(500, str(exc))
    return ok({"devices": devices})


@router.post("/virtual-audio/install")
async def virtual_audio_install() -> dict[str, Any]:
    if not va_mod._is_windows():
        raise HTTPException(400, "L’installation automatique de VB-CABLE est disponible uniquement sous Windows")
    manager = get_job_manager()
    active = manager.active_for("va_install", "vbcable")
    if active:
        return ok({"job": active.to_dict(include_logs=False)})

    def task(job) -> dict[str, Any]:
        return va_mod.install(
            log=lambda m: job_log(job, m),
            progress=lambda f, m: job_progress(job, f, m),
            should_stop=lambda: job_should_stop(job),
        )

    job = manager.submit("virtual_audio", "Installation de VB-CABLE", task, meta={"va_install": "vbcable"})
    return ok({"job": job.to_dict(include_logs=False)})


# ------------------------------------------------------------------- song
@router.post("/song/convert")
async def song_convert(
    file: UploadFile = File(...),
    model_id: str = Form(...),
    index_file: str = Form(""),
    speaker_id: int = Form(0),
    pitch: int = Form(0),
    f0_method: str = Form(""),
    index_rate: float = Form(0.75),
    rms_mix_rate: float = Form(1.0),
    protect: float = Form(0.33),
    formant: float = Form(0.0),
    filter_radius: int = Form(3),
    output_format: str = Form("wav"),
    separation_model: str = Form("UVR-MDX-NET-Inst_HQ_3.onnx"),
    instrumental_gain_db: float = Form(0.0),
    vocal_gain_db: float = Form(0.0),
) -> dict[str, Any]:
    from backend.api.conversion import _parse_params, _save_upload
    from backend.core.audio import ensure_ffmpeg_in_path
    from backend.core.song import convert_song

    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Fichier vide")
    if len(raw) > 1024 * 1024 * 1024:
        raise HTTPException(413, "Fichier trop volumineux (max 1 Go)")
    try:
        params, _extra = _parse_params(
            {
                "model_id": model_id,
                "index_file": index_file or None,
                "speaker_id": speaker_id,
                "pitch": pitch,
                "f0_method": f0_method or None,
                "index_rate": index_rate,
                "rms_mix_rate": rms_mix_rate,
                "protect": protect,
                "formant": formant,
                "filter_radius": filter_radius,
                "output_format": "wav",
            }
        )
    except Exception as exc:
        raise HTTPException(400, str(exc))
    fmt = (output_format or "wav").lower()
    if fmt not in ("wav", "flac", "mp3", "ogg", "m4a", "opus"):
        fmt = "wav"
    upload_dir = UPLOADS_DIR / ("song_" + uuid.uuid4().hex[:12])
    input_path = _save_upload(upload_dir, file.filename or "song.mp3", raw)
    manager = get_job_manager()

    def task(job) -> dict[str, Any]:
        try:
            job_log(job, f"[Chanson] {input_path.name} · modèle {Path(params.model_path).name} · pitch {params.pitch:+d} · F0 {params.f0_method}")
            job_progress(job, 0.02, "Préparation…")
            ensure_ffmpeg_in_path()
            res = convert_song(
                input_path,
                params,
                job_id=job.id,
                output_format=fmt,
                separation_model=separation_model,
                instrumental_gain_db=instrumental_gain_db,
                vocal_gain_db=vocal_gain_db,
                log=lambda m: job_log(job, m),
                progress=lambda f, m: job_progress(job, f, m),
                should_stop=lambda: job_should_stop(job),
            )
            out_path = Path(res["path"])
            res["rel_path"] = relative_output(out_path)
            res["url"] = output_url(out_path)
            sep = res.get("separation") or {}
            for key, url_key in (("vocals_path", "vocals_url"), ("instrumental_path", "instrumental_url")):
                p = sep.get(key)
                if p and Path(p).is_file():
                    sep[url_key] = output_url(p)
            res["input_name"] = input_path.name
            return res
        finally:
            _cleanup(upload_dir)

    job = manager.submit("song", f"Chanson → RVC · {input_path.name}", task, meta={"model": params.model_path, "output_format": fmt})
    return ok({"job": job.to_dict(include_logs=False)})


# ------------------------------------------------------------------ camera
@router.get("/camera/status")
async def camera_status() -> dict[str, Any]:
    return ok(await asyncio.to_thread(camera_mod.status))


@router.post("/camera/install")
async def camera_install() -> dict[str, Any]:
    manager = get_job_manager()
    active = manager.active_for("camera_install", "models")
    if active:
        return ok({"job": active.to_dict(include_logs=False)})

    def task(job) -> dict[str, Any]:
        return camera_mod.install_models(
            log=lambda m: job_log(job, m),
            progress=lambda f, m: job_progress(job, f, m),
            should_stop=lambda: job_should_stop(job),
        )

    job = manager.submit("camera", "Installation des modèles Caméra (840 Mo)", task, meta={"camera_install": "models"})
    return ok({"job": job.to_dict(include_logs=False)})


@router.get("/camera/targets")
async def camera_targets() -> dict[str, Any]:
    return ok({"targets": camera_mod.list_targets()})


@router.post("/camera/targets")
async def camera_target_add(file: UploadFile = File(...), name: str = Form("Visage")) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Image vide")
    if len(raw) > 30 * 1024 * 1024:
        raise HTTPException(413, "Image trop volumineuse (max 30 Mo)")
    if not camera_mod.models_ready():
        raise HTTPException(409, "Les modèles Caméra ne sont pas installés. Installez-les depuis l’onglet Caméra.")
    try:
        target = await asyncio.to_thread(camera_mod.create_target, raw, name)
        return ok({"target": target})
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Analyse de la photo impossible: {exc}")


@router.delete("/camera/targets/{target_id}")
async def camera_target_delete(target_id: str) -> dict[str, Any]:
    try:
        return ok(camera_mod.delete_target(target_id))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))


@ws_router.websocket("/ws/camera")
async def camera_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    embedding: np.ndarray | None = None
    started = False
    send_lock = asyncio.Lock()

    async def send_json(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    try:
        await send_json({"type": "hello", "message": "RVC Studio Caméra prêt"})
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            raw = message.get("bytes")
            if raw is not None:
                if embedding is None or not started:
                    await send_json({"type": "error", "message": "Caméra non démarrée : envoyez {type:'start', target_id}"})
                    continue
                try:
                    def _run_frame(data: bytes = raw):
                        import cv2  # type: ignore

                        arr = np.frombuffer(data, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is None:
                            raise ValueError("Trame JPEG invalide")
                        proc = camera_mod.get_processor()
                        out, faces, ms = proc.process_frame(frame, embedding)
                        ok_enc, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                        if not ok_enc:
                            raise RuntimeError("Encodage JPEG impossible")
                        return buf.tobytes(), faces, ms

                    out_bytes, _faces, _ms = await asyncio.to_thread(_run_frame)
                    async with send_lock:
                        await websocket.send_bytes(out_bytes)
                except Exception as exc:
                    await send_json({"type": "error", "message": str(exc)})
                continue

            text = message.get("text")
            if text is None:
                continue
            import json as _json

            try:
                msg = _json.loads(text)
            except Exception:
                await send_json({"type": "error", "message": "Message JSON invalide"})
                continue
            mtype = str(msg.get("type") or "")
            try:
                if mtype == "start":
                    target_id = str(msg.get("target_id") or "")
                    if not target_id:
                        await send_json({"type": "error", "message": "Aucune photo source sélectionnée"})
                        continue
                    if not camera_mod.models_ready():
                        await send_json({"type": "error", "message": "Les modèles Caméra ne sont pas installés"})
                        continue
                    meta, emb = await asyncio.to_thread(camera_mod.load_target_embedding, target_id)
                    await asyncio.to_thread(camera_mod.get_processor)
                    embedding = emb
                    started = True
                    await send_json(
                        {
                            "type": "ready",
                            "target": {"id": meta["id"], "name": meta.get("name"), "thumb_url": f"/files/camera/targets/{meta['id']}_thumb.jpg"},
                        }
                    )
                elif mtype == "stop":
                    embedding = None
                    started = False
                    await send_json({"type": "stopped"})
                elif mtype == "ping":
                    await send_json({"type": "pong"})
                else:
                    await send_json({"type": "error", "message": f"Type de message inconnu: {mtype}"})
            except FileNotFoundError as exc:
                await send_json({"type": "error", "message": str(exc)})
            except Exception as exc:
                traceback.print_exc()
                await send_json({"type": "error", "message": str(exc)})
    except WebSocketDisconnect:
        pass
    finally:
        embedding = None


# ----------------------------------------------------- Hugging Face import
@router.get("/catalog/inspect-url")
async def catalog_inspect_url(url: str) -> dict[str, Any]:
    try:
        data = await asyncio.to_thread(assets_mod.inspect_hf_url, url)
        return ok(data)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Impossible d’analyser le lien Hugging Face : {exc}")


@router.post("/catalog/import-url")
async def catalog_import_url(request: Request) -> dict[str, Any]:
    data = await json_body(request)
    url = str(data.get("url") or "").strip()
    if not url:
        raise HTTPException(400, "Lien Hugging Face manquant")
    paths = data.get("paths") or data.get("files") or None
    if paths is not None and not isinstance(paths, list):
        paths = [str(paths)]
    manager = get_job_manager()
    active = manager.active_for("hf_url", url)
    if active:
        return ok({"job": active.to_dict(include_logs=False)})

    def task(job) -> dict[str, Any]:
        res = assets_mod.download_hf_url(
            url,
            selected_paths=[str(p) for p in paths] if paths else None,
            log=lambda m: job_log(job, m),
            progress=lambda f, m: job_progress(job, f, m),
            should_stop=lambda: job_should_stop(job),
        )
        for item in res.get("downloaded", []):
            job_log(job, f"[Hugging Face] {item['filename']} importé ({item['kind']}) · {item['size_bytes'] / 1048576:.1f} Mo")
        return res

    job = manager.submit("download", f"Import Hugging Face · {url[:60]}", task, meta={"hf_url": url})
    return ok({"job": job.to_dict(include_logs=False)})


# ------------------------------------------------------------ bulk library
@router.post("/models/bulk-import")
async def models_bulk_import(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    items: list[tuple[str, bytes]] = []
    for f in files:
        raw = await f.read()
        if raw:
            items.append((f.filename or "model.pth", raw))
    if not items:
        raise HTTPException(400, "Aucun fichier fourni")
    res = await asyncio.to_thread(models_mod.bulk_import_uploads, items)
    return ok(res)


@router.post("/models/import-folder")
async def models_import_folder(request: Request) -> dict[str, Any]:
    data = await json_body(request)
    folder = str(data.get("folder") or "").strip()
    if not folder:
        raise HTTPException(400, "Chemin de dossier manquant")
    recursive = data.get("recursive", True)
    try:
        res = await asyncio.to_thread(models_mod.import_folder, folder, bool(recursive))
        return ok(res)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
