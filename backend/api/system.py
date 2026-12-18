"""System, settings, jobs, assets, catalogue and outputs endpoints."""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend import __version__
from backend.api.deps import delete_output_file, json_body, list_output_files, ok
from backend.config import (
    CONFIG_DIR,
    DATASETS_DIR,
    DEFAULT_PORT,
    LOGS_DIR,
    OUTPUTS_DIR,
    ROOT,
    load_settings,
    save_settings,
)
from backend.core import assets as assets_mod
from backend.core import models as models_mod
from backend.core.experiments import list_experiments
from backend.core.jobs import get_job_manager, job_log, job_progress, job_should_stop
from backend.core.runtime import apply_cpu_threads as _apply_cpu_threads, get_device_preference, system_info
from backend.rvc.f0 import available_f0_methods

router = APIRouter()
_START_TIME = time.time()


@router.get("/health")
async def health() -> dict[str, Any]:
    return ok(
        {
            "status": "ok",
            "version": __version__,
            "uptime": round(time.time() - _START_TIME, 1),
            "timestamp": time.time(),
        }
    )


@router.get("/system/info")
async def api_system_info() -> dict[str, Any]:
    info = system_info()
    settings = load_settings()
    info["settings"] = settings
    info["f0_methods"] = available_f0_methods()
    info["device_preference"] = get_device_preference()
    info["paths"] = {
        "root": str(ROOT),
        "assets": str(ROOT / "assets"),
        "outputs": str(OUTPUTS_DIR),
        "logs": str(LOGS_DIR),
    }
    info["features"] = {
        "onnx_export": True,
        "onnx_inference": True,
        "batch_conversion": True,
        "realtime": True,
        "training": True,
        "separation": True,
        "remote_models": True,
    }
    return ok(info)


@router.get("/settings")
async def get_settings() -> dict[str, Any]:
    return ok({"settings": load_settings(), "defaults": {"device": "auto", "output_format": "wav", "default_f0_method": "harvest", "cpu_threads": 0, "hf_endpoint": "https://huggingface.co"}})


@router.post("/settings")
async def post_settings(request: Request) -> dict[str, Any]:
    data = await json_body(request)
    allowed: dict[str, Any] = {}
    if "device" in data:
        dev = str(data["device"] or "auto").strip().lower()
        if dev not in ("auto", "cpu", "cuda", "cuda:0", "mps"):
            raise HTTPException(400, "Périphérique invalide")
        allowed["device"] = dev
    if "output_format" in data:
        fmt = str(data["output_format"] or "wav").lower()
        if fmt not in ("wav", "flac", "mp3", "ogg", "m4a", "opus"):
            raise HTTPException(400, "Format de sortie invalide")
        allowed["output_format"] = fmt
    if "default_f0_method" in data:
        method = str(data["default_f0_method"] or "harvest").lower()
        avail = available_f0_methods()
        if method not in avail:
            raise HTTPException(400, "Méthode F0 invalide")
        allowed["default_f0_method"] = method
    if "cpu_threads" in data:
        try:
            allowed["cpu_threads"] = max(0, min(256, int(data["cpu_threads"] or 0)))
        except Exception:
            raise HTTPException(400, "cpu_threads invalide")
    if "hf_endpoint" in data:
        endpoint = str(data["hf_endpoint"] or "https://huggingface.co").strip().rstrip("/")
        if not endpoint.startswith(("http://", "https://")):
            raise HTTPException(400, "Point de terminaison Hugging Face invalide")
        allowed["hf_endpoint"] = endpoint
    settings = save_settings(allowed)
    if allowed:
        try:
            from backend.rvc.inference import reset_engines
            from backend.rvc.f0 import clear_rmvpe_cache
            from backend.rvc.hubert import clear_hubert_cache

            _apply_cpu_threads()
            if "device" in allowed:
                reset_engines(allowed["device"])
            if "hf_endpoint" in allowed:
                clear_rmvpe_cache()
                clear_hubert_cache()
        except Exception:
            pass
    info = system_info()
    return ok({"settings": settings, "system": {"device": info["device"], "dtype": info["dtype"], "cpu_threads": info["cpu_threads"], "is_half": info["is_half"]}})


@router.get("/f0/methods")
async def f0_methods() -> dict[str, Any]:
    methods = available_f0_methods()
    settings = load_settings()
    return ok({"methods": methods, "default": settings.get("default_f0_method", "harvest")})


@router.get("/dashboard")
async def dashboard() -> dict[str, Any]:
    info = system_info()
    assets_status = assets_mod.asset_status()
    models = models_mod.list_models()
    experiments = list_experiments()
    jobs = get_job_manager().list(include_logs=False)
    return ok(
        {
            "system": {
                "version": info["version"],
                "torch": info["torch"],
                "cuda_available": info["cuda_available"],
                "gpus": info["gpus"],
                "device": info["device"],
                "dtype": info["dtype"],
                "ram_available_gb": info["ram_available_gb"],
                "ram_total_gb": info["ram_total_gb"],
                "disk_free_gb": info["disk_free_gb"],
                "cpu_count": info["cpu_count"],
                "onnx_providers": info["onnx_providers"],
            },
            "models": {"total": len(models), "items": models[:6], "stats": models_mod.model_stats()},
            "assets": assets_status,
            "missing_required_assets": [a for a in assets_status if a["required"] and not a["installed"]],
            "experiments": {"total": len(experiments), "items": experiments[:4]},
            "jobs": {"active": [j for j in jobs if j["status"] in ("running", "queued")][:8], "recent": jobs[:6]},
            "outputs": {"recent": list_output_files(limit=8)},
            "f0_methods": available_f0_methods(),
        }
    )


# ------------------------------------------------------------------ jobs
@router.get("/jobs")
async def list_jobs(type: str | None = None, logs: bool = False) -> dict[str, Any]:
    return ok({"jobs": get_job_manager().list(job_type=type, include_logs=logs)})


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, logs: int = 400) -> dict[str, Any]:
    job = get_job_manager().get(job_id)
    if not job:
        raise HTTPException(404, "Tâche introuvable")
    data = job.to_dict(include_logs=True, log_tail=max(1, min(2000, logs)))
    return ok({"job": data})


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict[str, Any]:
    if not get_job_manager().cancel(job_id):
        raise HTTPException(404, "Tâche introuvable ou déjà terminée")
    return ok({"cancelled": job_id})


# ------------------------------------------------------------------ assets
@router.get("/assets")
async def list_assets() -> dict[str, Any]:
    return ok({"assets": assets_mod.asset_status()})


@router.post("/assets/{asset_id}/download")
async def asset_download(asset_id: str, request: Request) -> dict[str, Any]:
    defs = {d["id"] for d in assets_mod.asset_status()}
    if asset_id not in defs:
        raise HTTPException(404, "Ressource inconnue")
    manager = get_job_manager()
    active = manager.active_for("asset_id", asset_id)
    if active:
        return ok({"job": active.to_dict(include_logs=False)})

    def task(job) -> dict[str, Any]:
        return assets_mod.download_asset(
            asset_id,
            log=lambda m: job_log(job, m),
            progress=lambda f, m: job_progress(job, f, m),
            should_stop=lambda: job_should_stop(job),
        )

    job = manager.submit("download", f"Téléchargement · {asset_id}", task, meta={"asset_id": asset_id})
    return ok({"job": job.to_dict(include_logs=False)})


@router.get("/catalog/remote")
async def catalog_remote(refresh: bool = False) -> dict[str, Any]:
    try:
        models = assets_mod.list_remote_models(refresh=refresh)
    except Exception as exc:
        raise HTTPException(502, f"Catalogue Hugging Face indisponible: {exc}")
    repo = "wok000/vcclient_model"
    out = []
    for m in models:
        files = []
        for f in m["files"]:
            p = str(f.get("path") or "")
            if not p.lower().endswith((".pth", ".onnx", ".index")):
                continue
            files.append({"filename": p.rsplit("/", 1)[-1], "kind": Path(p).suffix.lstrip(".").lower(), "size_bytes": f.get("size")})
        if not files:
            continue
        out.append({**m, "files": files})
    return ok({"repository": repo, "models": out, "count": len(out)})


@router.post("/catalog/download")
async def catalog_download(request: Request) -> dict[str, Any]:
    data = await json_body(request)
    model_id = str(data.get("id") or "").strip().strip("/")
    if not model_id:
        raise HTTPException(400, "Identifiant de modèle distant manquant")
    manager = get_job_manager()
    active = manager.active_for("remote_id", model_id)
    if active:
        return ok({"job": active.to_dict(include_logs=False)})

    def task(job) -> dict[str, Any]:
        return assets_mod.download_remote_model(
            model_id,
            log=lambda m: job_log(job, m),
            progress=lambda f, m: job_progress(job, f, m),
            should_stop=lambda: job_should_stop(job),
        )

    job = manager.submit("download", f"Modèle distant · {model_id}", task, meta={"remote_id": model_id})
    return ok({"job": job.to_dict(include_logs=False)})


# ------------------------------------------------------------------ outputs
@router.get("/outputs")
async def outputs(category: str | None = None, limit: int = 300) -> dict[str, Any]:
    return ok({"files": list_output_files(limit=max(1, min(1000, limit)), category=category)})


@router.post("/outputs/delete")
async def outputs_delete(request: Request) -> dict[str, Any]:
    data = await json_body(request)
    rel = str(data.get("rel_path") or "")
    if not rel:
        raise HTTPException(400, "Chemin manquant")
    try:
        return ok(delete_output_file(rel))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
