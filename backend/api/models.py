"""Model management, ONNX export, extraction, merge and FAISS index endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from backend.api.deps import json_body, ok, to_float, to_int
from backend.config import ONNX_DIR, ensure_dirs
from backend.core import models as models_mod
from backend.core.errors import AppError, ConflictError, NotFoundError
from backend.core.jobs import get_job_manager, job_log, job_progress, job_should_stop
from backend.rvc.export_onnx import export_onnx, verify_onnx

router = APIRouter()


def _handle(exc: Exception) -> HTTPException:
    if isinstance(exc, AppError):
        return HTTPException(exc.status_code, str(exc))
    if isinstance(exc, FileNotFoundError):
        return HTTPException(404, str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(400, str(exc))
    return HTTPException(500, str(exc))


@router.get("/models")
async def list_models() -> dict[str, Any]:
    models = models_mod.list_models()
    return ok({"models": models, "stats": models_mod.model_stats()})


@router.post("/models/upload")
async def upload_model(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(400, "Fichier vide")
    if len(data) > 2 * 1024 * 1024 * 1024:
        raise HTTPException(413, "Fichier trop volumineux (max 2 Go)")
    try:
        model = models_mod.save_uploaded_model(file.filename or "model.pth", data)
        return ok({"model": model})
    except Exception as exc:
        raise _handle(exc)


@router.post("/models/extract")
async def extract_model(request: Request) -> dict[str, Any]:
    """Extract a compact inference model from a training or full checkpoint (job)."""
    data = await json_body(request)
    source_id = str(data.get("source") or data.get("model_id") or "").strip()
    if not source_id:
        raise HTTPException(400, "Modèle source manquant")
    try:
        source_path = models_mod.resolve_model_path(source_id)
    except Exception as exc:
        raise _handle(exc)
    filename = str(data.get("filename") or (source_path.stem + "_small.pth")).strip()
    sr = data.get("sr")
    f0 = data.get("f0")
    version = data.get("version") or None
    info = str(data.get("info") or "").strip()
    name = str(data.get("name") or Path(filename).stem).strip()
    manager = get_job_manager()

    def task(job) -> dict[str, Any]:
        job_log(job, f"[Extraction] {source_path.name} → {filename}")
        job_progress(job, 0.15, "Lecture du checkpoint…")
        if job_should_stop(job):
            from backend.core.errors import JobCancelled

            raise JobCancelled()
        res = models_mod.extract_small_model_task(
            source_path,
            filename,
            sr=to_int(sr, 0) or None,
            f0=None if f0 is None or f0 == "" else to_int(f0, 1),
            version=version,
            info=info,
            name=name,
        )
        out = Path(res["path"])
        job_log(job, f"[Extraction] Modèle créé: {out.name} ({out.stat().st_size / 1048576:.1f} Mo)")
        job_progress(job, 1.0, "Extraction terminée")
        return {
            "model_id": out.name,
            "model_path": str(out),
            "version": res.get("version"),
            "sr": res.get("sr"),
            "f0": res.get("f0"),
            "n_spk": res.get("n_spk"),
        }

    job = manager.submit("extract", f"Extraction · {source_path.name}", task, meta={"source": source_id})
    return ok({"job": job.to_dict(include_logs=False)})


@router.post("/models/merge")
async def merge_models_api(request: Request) -> dict[str, Any]:
    data = await json_body(request)
    model_a = str(data.get("model_a") or data.get("a") or "").strip()
    model_b = str(data.get("model_b") or data.get("b") or "").strip()
    if not model_a or not model_b:
        raise HTTPException(400, "Deux modèles sont requis pour la fusion")
    if model_a == model_b:
        raise HTTPException(400, "Choisissez deux modèles différents")
    alpha = to_float(data.get("alpha"), 0.5)
    if not (0.0 <= alpha <= 1.0):
        raise HTTPException(400, "alpha doit être entre 0 et 1")
    try:
        path_a = models_mod.resolve_model_path(model_a)
        path_b = models_mod.resolve_model_path(model_b)
    except Exception as exc:
        raise _handle(exc)
    filename = str(data.get("filename") or f"merge_{path_a.stem}_{path_b.stem}.pth").strip()
    info = str(data.get("info") or "").strip()
    manager = get_job_manager()

    def task(job) -> dict[str, Any]:
        job_log(job, f"[Fusion] {path_a.name} ({alpha * 100:.0f}%) + {path_b.name} ({(1 - alpha) * 100:.0f}%)")
        job_progress(job, 0.2, "Chargement des modèles…")
        if job_should_stop(job):
            from backend.core.errors import JobCancelled

            raise JobCancelled()
        res = models_mod.merge_models_task(path_a, path_b, alpha, filename, info=info)
        out = Path(res["path"])
        job_log(job, f"[Fusion] Modèle créé: {out.name}")
        job_progress(job, 1.0, "Fusion terminée")
        return {"model_id": out.name, "model_path": str(out), "version": res.get("version"), "sr": res.get("sr"), "f0": res.get("f0")}

    job = manager.submit("merge", f"Fusion · {path_a.stem} + {path_b.stem}", task, meta={"model_a": model_a, "model_b": model_b})
    return ok({"job": job.to_dict(include_logs=False)})


@router.get("/models/{model_id}")
async def get_model(model_id: str) -> dict[str, Any]:
    try:
        return ok({"model": models_mod.get_model(model_id)})
    except Exception as exc:
        raise _handle(exc)


@router.patch("/models/{model_id}")
async def patch_model(model_id: str, request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        model = models_mod.update_model_meta(model_id, data)
        return ok({"model": model})
    except Exception as exc:
        raise _handle(exc)


@router.delete("/models/{model_id}")
async def delete_model(model_id: str) -> dict[str, Any]:
    try:
        return ok(models_mod.delete_model(model_id))
    except Exception as exc:
        raise _handle(exc)


@router.post("/models/{model_id}/export-onnx")
async def export_model_onnx(model_id: str, request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        model_path = models_mod.resolve_model_path(model_id)
    except Exception as exc:
        raise _handle(exc)
    if model_path.suffix.lower() != ".pth":
        raise HTTPException(400, "Seuls les modèles PyTorch .pth peuvent être exportés en ONNX")
    ensure_dirs()
    raw_name = str(data.get("filename") or (model_path.stem + ".onnx")).strip()
    if not raw_name.lower().endswith(".onnx"):
        raw_name += ".onnx"
    out_name = Path(raw_name).name
    output_path = ONNX_DIR / out_name
    if output_path.exists():
        n = 2
        while (ONNX_DIR / f"{Path(out_name).stem}_{n}.onnx").exists():
            n += 1
        output_path = ONNX_DIR / f"{Path(out_name).stem}_{n}.onnx"
    opset = max(11, min(19, to_int(data.get("opset"), 17)))
    manager = get_job_manager()
    active = manager.active_for("export_model", model_id)
    if active:
        return ok({"job": active.to_dict(include_logs=False)})

    def task(job) -> dict[str, Any]:
        res = export_onnx(
            model_path,
            output_path,
            opset=opset,
            log=lambda m: job_log(job, m),
            progress=lambda f, m: job_progress(job, f * 0.85, m),
            should_stop=lambda: job_should_stop(job),
        )
        job_progress(job, 0.9, "Vérification ONNX Runtime…")
        job_log(job, "[ONNX] Vérification de l'inférence avec ONNX Runtime…")
        try:
            ver = verify_onnx(output_path, test_frames=64)
            job_log(
                job,
                f"[ONNX] Vérification {'OK' if ver['ok'] else 'ÉCHEC'}: sortie {ver['output_shape']} en {ver['elapsed']}s",
            )
        except Exception as exc:
            ver = {"ok": False, "error": str(exc)}
            job_log(job, f"[ONNX][Avertissement] Vérification impossible: {exc}")
        job_progress(job, 1.0, "Export ONNX terminé")
        return {
            "model_id": output_path.name,
            "filename": output_path.name,
            "path": str(output_path),
            "size_bytes": res["size_bytes"],
            "metadata": res["metadata"],
            "verify": ver,
        }

    job = manager.submit("export", f"Export ONNX · {model_path.name}", task, meta={"export_model": model_id})
    return ok({"job": job.to_dict(include_logs=False)})


# ------------------------------------------------------------------ indices
@router.get("/indices")
async def list_indices() -> dict[str, Any]:
    indices = models_mod.list_indices()
    return ok({"indices": indices})


@router.post("/indices/upload")
async def upload_index(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(400, "Fichier vide")
    try:
        return ok({"index": models_mod.save_uploaded_index(file.filename or "model.index", data)})
    except Exception as exc:
        raise _handle(exc)


@router.delete("/indices/{filename}")
async def delete_index(filename: str) -> dict[str, Any]:
    try:
        return ok(models_mod.delete_index(filename))
    except Exception as exc:
        raise _handle(exc)
