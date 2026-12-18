"""Training experiments API: dataset, pipeline stages, training jobs and monitoring."""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from backend.api.deps import json_body, ok, to_bool, to_int
from backend.config import LOGS_DIR, ensure_dirs, load_settings
from backend.core import experiments as ex
from backend.core.errors import JobCancelled
from backend.core.jobs import get_job_manager, job_log, job_progress, job_should_stop
from backend.rvc.trainer.dataset import (
    extract_f0_files,
    extract_features,
    preprocess_experiment,
    train_index,
)
from backend.rvc.trainer.training import train_model

router = APIRouter()

LOG_FILES = ("preprocess.log", "extract.log", "index.log", "train.log")


def _enrich(summary: dict[str, Any]) -> dict[str, Any]:
    stages = summary.setdefault("stages", {})
    meta = summary
    exp_id = meta["id"]
    exp_dir = ex.exp_dir_for(exp_id)
    pp = stages.get("preprocess", {})
    slices = int(pp.get("slices") or 0)
    f0_count = int(stages.get("features", {}).get("f0_count") or 0)
    feat_count = int(stages.get("features", {}).get("count") or 0)
    state_stages = (ex.load_state(exp_id).get("stages") or {}) if exp_dir.is_dir() else {}
    f0_done = slices > 0 and f0_count >= slices
    stages["f0"] = {
        "done": f0_done,
        "count": f0_count,
        "slices": slices,
        "last": state_stages.get("f0", {}),
    }
    # Consider features done when files exist for every slice (or state says done and count > 0).
    stages["features"]["done"] = bool(feat_count > 0 and (slices == 0 or feat_count >= slices or stages["features"].get("done")))
    stages["features"]["total"] = slices
    stages["index"]["done"] = bool(stages["index"].get("done") or stages["index"].get("indexes"))
    weights = LOGS_DIR.parent / "assets" / "weights" / f"{exp_id}.pth"
    if weights.is_file() and stages.get("train", {}).get("model_ready"):
        stages["train"]["model_id"] = weights.name
    manager = get_job_manager()
    active = manager.active_for("exp_id", exp_id)
    summary["active_job"] = active.to_dict(include_logs=False) if active else None
    summary["ready_to_train"] = bool(slices > 0 and f0_done and stages["features"]["done"] and stages["index"]["done"])
    return summary


def _get_summary(exp_id: str) -> dict[str, Any]:
    try:
        return _enrich(ex.experiment_summary(exp_id))
    except FileNotFoundError:
        raise HTTPException(404, f"Expérience introuvable: {exp_id}")


def _set_stage(exp_id: str, stage: str, **fields: Any) -> None:
    try:
        state = ex.load_state(exp_id)
    except Exception:
        state = {"status": "created", "stages": {}}
    state.setdefault("stages", {})[stage] = {**fields, "at": ex.now_iso()}
    state["status"] = fields.get("status", state.get("status", "created"))
    try:
        ex.save_state(exp_id, state)
    except Exception:
        pass


def _sync_config_epochs(exp_id: str, epochs: int, batch_size: int, f0_method: str | None = None) -> None:
    try:
        cfg = ex.load_config(exp_id)
        cfg.setdefault("train", {})
        cfg["train"]["epochs"] = epochs
        cfg["train"]["batch_size"] = batch_size
        cfg["preprocess"] = {}
        if f0_method:
            cfg["f0_method"] = f0_method
        ex.save_config(exp_id, cfg)
    except Exception:
        pass


# ------------------------------------------------------------------ experiments
@router.get("/training/experiments")
async def list_experiments() -> dict[str, Any]:
    items = []
    for s in ex.list_experiments():
        try:
            items.append(_enrich(s))
        except Exception:
            items.append(s)
    return ok({"experiments": items})


@router.post("/training/experiments")
async def create_experiment(request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        meta = ex.create_experiment(data)
    except Exception as exc:
        raise HTTPException(400, str(exc))
    return ok({"experiment": _get_summary(meta["id"])})


@router.get("/training/experiments/{exp_id}")
async def get_experiment(exp_id: str) -> dict[str, Any]:
    return ok({"experiment": _get_summary(exp_id)})


@router.patch("/training/experiments/{exp_id}")
async def patch_experiment(exp_id: str, request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        meta = ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est en cours pour cette expérience")
    updates: dict[str, Any] = {}
    for key in ("name", "epochs", "batch_size", "save_every", "pretrain"):
        if key in data and data[key] is not None:
            updates[key] = data[key]
    try:
        meta = ex.update_experiment(exp_id, updates)
    except Exception as exc:
        raise HTTPException(400, str(exc))
    cfg = ex.load_config(exp_id)
    cfg.setdefault("train", {})
    if "epochs" in updates:
        cfg["train"]["epochs"] = int(meta["epochs"])
    if "batch_size" in updates:
        cfg["train"]["batch_size"] = int(meta["batch_size"])
    ex.save_config(exp_id, cfg)
    return ok({"experiment": _get_summary(exp_id)})


@router.delete("/training/experiments/{exp_id}")
async def delete_experiment(exp_id: str) -> dict[str, Any]:
    try:
        ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    active = get_job_manager().active_for("exp_id", exp_id)
    if active:
        get_job_manager().cancel(active.id)
        # Give the worker a moment to stop before deleting files.
        time.sleep(0.3)
    try:
        ex.delete_experiment(exp_id)
    except Exception as exc:
        raise HTTPException(500, f"Suppression impossible: {exc}")
    return ok({"deleted": exp_id})


# ------------------------------------------------------------------ speakers
@router.post("/training/experiments/{exp_id}/speakers")
async def add_speaker(exp_id: str, request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        meta = ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est en cours pour cette expérience")
    name = str(data.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "Nom du locuteur manquant")
    speakers = list(meta.get("speakers") or [{"id": 0, "name": "Voix principale"}])
    if len(speakers) >= 32:
        raise HTTPException(400, "Maximum 32 locuteurs par modèle")
    speakers.append({"id": len(speakers), "name": name[:60]})
    meta["speakers"] = speakers
    ex.update_experiment(exp_id, {"speakers": speakers})
    cfg = ex.load_config(exp_id)
    cfg["n_spk"] = len(speakers)
    cfg.setdefault("model", {})["spk_embed_dim"] = len(speakers)
    cfg["speaker_info"] = speakers
    ex.save_config(exp_id, cfg)
    return ok({"experiment": _get_summary(exp_id)})


@router.delete("/training/experiments/{exp_id}/speakers/{speaker_id}")
async def remove_speaker(exp_id: str, speaker_id: int) -> dict[str, Any]:
    try:
        meta = ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est en cours pour cette expérience")
    speakers = list(meta.get("speakers") or [])
    if len(speakers) <= 1:
        raise HTTPException(400, "Impossible de supprimer le dernier locuteur")
    if speaker_id < 0 or speaker_id >= len(speakers):
        raise HTTPException(404, "Locuteur introuvable")
    speakers = [s for s in speakers if int(s["id"]) != speaker_id]
    # Re-index speaker ids contiguously.
    remap: dict[int, int] = {}
    for new_id, s in enumerate(speakers):
        old_id = int(s["id"])
        remap[old_id] = new_id
        s["id"] = new_id
    # Any audio assigned to the removed speaker goes back to speaker 0.
    manifest = ex.read_manifest(exp_id)
    for entry in manifest.get("entries", []):
        old = int(entry.get("speaker_id", 0))
        if old == speaker_id:
            entry["speaker_id"] = 0
            entry["speaker_name"] = speakers[0]["name"]
        elif old in remap:
            entry["speaker_id"] = remap[old]
            entry["speaker_name"] = speakers[remap[old]]["name"]
    ex.write_manifest(exp_id, manifest)
    meta["speakers"] = speakers
    ex.update_experiment(exp_id, {"speakers": speakers})
    cfg = ex.load_config(exp_id)
    cfg["n_spk"] = len(speakers)
    cfg.setdefault("model", {})["spk_embed_dim"] = len(speakers)
    cfg["speaker_info"] = speakers
    ex.save_config(exp_id, cfg)
    # Dataset changes invalidate previous feature/index artifacts.
    state = ex.load_state(exp_id)
    if state.get("stages", {}).get("train", {}).get("done"):
        state["stages"]["train"]["done"] = False
        ex.save_state(exp_id, state)
    return ok({"experiment": _get_summary(exp_id)})


# ------------------------------------------------------------------ dataset
@router.get("/training/experiments/{exp_id}/dataset")
async def get_dataset(exp_id: str) -> dict[str, Any]:
    try:
        ex.read_experiment(exp_id)
        entries = ex.manifest_entries(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    return ok({"entries": entries, "count": len(entries), "total_duration": round(sum(float(e.get("duration") or 0) for e in entries), 2)})


@router.post("/training/experiments/{exp_id}/dataset")
async def upload_dataset(
    exp_id: str,
    files: list[UploadFile] = File(...),
    speaker_id: int = Form(0),
) -> dict[str, Any]:
    try:
        ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est en cours pour cette expérience")
    added = []
    errors = []
    for f in files:
        raw = await f.read()
        if not raw:
            errors.append({"filename": f.filename, "error": "Fichier vide"})
            continue
        try:
            added.append(ex.add_dataset_audio(exp_id, raw, f.filename or "audio.wav", speaker_id=speaker_id))
        except Exception as exc:
            errors.append({"filename": f.filename, "error": str(exc)})
    return ok({"added": added, "errors": errors, "experiment": _get_summary(exp_id)})


@router.post("/training/experiments/{exp_id}/dataset/folder")
async def import_folder(exp_id: str, request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est en cours pour cette expérience")
    folder = str(data.get("folder") or "").strip().strip('"')
    if not folder or not Path(folder).is_dir():
        raise HTTPException(400, "Dossier introuvable")
    try:
        added = ex.import_dataset_folder(exp_id, folder, speaker_id=to_int(data.get("speaker_id"), 0), recursive=to_bool(data.get("recursive"), True))
    except Exception as exc:
        raise HTTPException(400, str(exc))
    return ok({"added": added, "count": len(added), "experiment": _get_summary(exp_id)})


@router.delete("/training/experiments/{exp_id}/dataset/{entry_id}")
async def delete_dataset_entry(exp_id: str, entry_id: str) -> dict[str, Any]:
    try:
        ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est en cours pour cette expérience")
    if not ex.remove_dataset_audio(exp_id, entry_id):
        raise HTTPException(404, "Élément introuvable")
    state = ex.load_state(exp_id)
    # Removing audio invalidates preprocessing and downstream stages.
    state["stages"] = {}
    state["status"] = "dataset"
    ex.save_state(exp_id, state)
    return ok({"removed": entry_id, "experiment": _get_summary(exp_id)})


# ------------------------------------------------------------------ logs
@router.get("/training/experiments/{exp_id}/logs")
async def experiment_logs(exp_id: str, name: str = "train.log", tail: int = 400) -> dict[str, Any]:
    try:
        ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if name not in LOG_FILES:
        raise HTTPException(400, "Journal inconnu")
    path = ex.exp_dir_for(exp_id) / name
    if not path.is_file():
        return ok({"name": name, "content": "", "exists": False})
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    tail = max(1, min(5000, tail))
    return ok({"name": name, "content": "\n".join(lines[-tail:]), "exists": True, "lines": len(lines)})


# ------------------------------------------------------------------ jobs
def _update_state_from_stage(exp_id: str, stage: str, payload: dict[str, Any]) -> None:
    _set_stage(exp_id, stage, **payload)


def _submit_pipeline_job(
    exp_id: str,
    title: str,
    job_type: str,
    runner: Callable[[Any, Callable[[float, str], None]], dict[str, Any]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    manager = get_job_manager()
    active = manager.active_for("exp_id", exp_id)
    if active:
        raise HTTPException(409, f"Une tâche est déjà en cours pour cette expérience: {active.title}")

    def task(job) -> dict[str, Any]:
        def log(message: str) -> None:
            job_log(job, message)

        def progress(frac: float, message: str) -> None:
            job_progress(job, frac, message)

        try:
            result = runner(log, progress)
            job_progress(job, 1.0, "Terminé")
            return result
        except JobCancelled:
            job_log(job, "[Annulation] Tâche interrompue, état sauvegardé.")
            raise
        except Exception as exc:
            job_log(job, f"[ERREUR] {exc}\n{traceback.format_exc()}")
            try:
                _set_stage(exp_id, str(meta.get("stage") or "pipeline"), done=False, error=str(exc), status="error")
            except Exception:
                pass
            raise

    job = manager.submit(job_type, title, task, meta={"exp_id": exp_id, **meta, "app_job": True})
    # Store log/progress hooks on job via manager; state file gets updated by wrappers.
    return job.to_dict(include_logs=False)


@router.post("/training/experiments/{exp_id}/preprocess")
async def job_preprocess(exp_id: str, request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        meta = ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    entries = ex.manifest_entries(exp_id)
    if not entries:
        raise HTTPException(400, "Le jeu de données est vide")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est déjà en cours pour cette expérience")
    options = data.get("options") or {}
    for k in ("per", "threshold", "min_length", "min_interval", "hop_size", "max_sil_kept"):
        if k in data and data[k] is not None:
            options[k] = data[k]

    def runner(log, progress) -> dict[str, Any]:
        _set_stage(exp_id, "preprocess", done=False, status="running")
        def wrapped_progress(f: float, m: str) -> None:
            progress(0.02 + f * 0.96, m)
        res = preprocess_experiment(
            exp_id,
            options=options,
            log=log,
            progress=wrapped_progress,
            should_stop=lambda: get_job_manager().get(current_job_id[0]).cancel_event.is_set() if current_job_id else False,
        )
        _set_stage(exp_id, "preprocess", done=True, status="preprocessed", **res)
        return res

    current_job_id: list[str | None] = [None]
    manager = get_job_manager()
    # Simpler cancellation check: poll through a mutable holder populated after submit.
    def task(job) -> dict[str, Any]:
        current_job_id[0] = job.id

        def log(m: str) -> None:
            job_log(job, m)

        def progress(f: float, m: str) -> None:
            job_progress(job, f, m)

        try:
            return runner(log, progress)
        except JobCancelled:
            _set_stage(exp_id, "preprocess", done=False, status="cancelled")
            raise
        except Exception as exc:
            _set_stage(exp_id, "preprocess", done=False, status="error", error=str(exc))
            job_log(job, f"[ERREUR] {exc}\n{traceback.format_exc()}")
            raise

    job = manager.submit("train", f"Prétraitement · {meta['name']}", task, meta={"exp_id": exp_id, "stage": "preprocess", "app_job": True})
    return ok({"job": job.to_dict(include_logs=False)})


@router.post("/training/experiments/{exp_id}/f0")
async def job_f0(exp_id: str, request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        meta = ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est déjà en cours pour cette expérience")
    method = str(data.get("f0_method") or load_settings().get("default_f0_method") or "harvest").lower()
    manager = get_job_manager()

    def task(job) -> dict[str, Any]:
        _set_stage(exp_id, "f0", done=False, status="running", method=method)
        try:
            res = extract_f0_files(
                exp_id,
                method=method,
                log=lambda m: job_log(job, m),
                progress=lambda f, m: job_progress(job, 0.02 + f * 0.96, m),
                should_stop=lambda: job_should_stop(job),
            )
            _set_stage(exp_id, "f0", done=res.get("failed", 0) == 0 and res.get("count", 0) > 0, status="extracted", method=method, **res)
            return res
        except JobCancelled:
            _set_stage(exp_id, "f0", done=False, status="cancelled")
            raise
        except Exception as exc:
            _set_stage(exp_id, "f0", done=False, status="error", error=str(exc))
            job_log(job, f"[ERREUR] {exc}\n{traceback.format_exc()}")
            raise

    job = manager.submit("train", f"Extraction F0 ({method.upper()}) · {meta['name']}", task, meta={"exp_id": exp_id, "stage": "f0", "app_job": True})
    return ok({"job": job.to_dict(include_logs=False)})


@router.post("/training/experiments/{exp_id}/features")
async def job_features(exp_id: str, request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        meta = ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est déjà en cours pour cette expérience")
    version = str(data.get("version") or meta["version"])
    manager = get_job_manager()

    def task(job) -> dict[str, Any]:
        _set_stage(exp_id, "features", done=False, status="running", version=version)
        try:
            res = extract_features(
                exp_id,
                version=version,
                log=lambda m: job_log(job, m),
                progress=lambda f, m: job_progress(job, 0.02 + f * 0.96, m),
                should_stop=lambda: job_should_stop(job),
            )
            _set_stage(exp_id, "features", done=res.get("failed", 0) == 0 and res.get("count", 0) > 0, status="extracted", **res)
            return res
        except JobCancelled:
            _set_stage(exp_id, "features", done=False, status="cancelled")
            raise
        except Exception as exc:
            _set_stage(exp_id, "features", done=False, status="error", error=str(exc))
            job_log(job, f"[ERREUR] {exc}\n{traceback.format_exc()}")
            raise

    job = manager.submit("train", f"Extraction HuBERT {version} · {meta['name']}", task, meta={"exp_id": exp_id, "stage": "features", "app_job": True})
    return ok({"job": job.to_dict(include_logs=False)})


@router.post("/training/experiments/{exp_id}/index")
async def job_index(exp_id: str, request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        meta = ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est déjà en cours pour cette expérience")
    version = str(data.get("version") or meta["version"])
    manager = get_job_manager()

    def task(job) -> dict[str, Any]:
        _set_stage(exp_id, "index", done=False, status="running", version=version)
        try:
            res = train_index(
                exp_id,
                version=version,
                log=lambda m: job_log(job, m),
                progress=lambda f, m: job_progress(job, 0.02 + f * 0.96, m),
                should_stop=lambda: job_should_stop(job),
            )
            _set_stage(exp_id, "index", done=True, status="indexed", version=version, indexes=[i["filename"] for i in res.get("indexes", [])])
            return res
        except JobCancelled:
            _set_stage(exp_id, "index", done=False, status="cancelled")
            raise
        except Exception as exc:
            _set_stage(exp_id, "index", done=False, status="error", error=str(exc))
            job_log(job, f"[ERREUR] {exc}\n{traceback.format_exc()}")
            raise

    job = manager.submit("train", f"Construction de l'index · {meta['name']}", task, meta={"exp_id": exp_id, "stage": "index", "app_job": True})
    return ok({"job": job.to_dict(include_logs=False)})


@router.post("/training/experiments/{exp_id}/train")
async def job_train(exp_id: str, request: Request) -> dict[str, Any]:
    data = await json_body(request)
    try:
        meta = ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est déjà en cours pour cette expérience")
    options = dict(data.get("options") or data or {})
    for key in ("epochs", "batch_size", "save_every", "resume", "restart", "allow_missing_pretrained", "device", "log_interval"):
        if key in data and data[key] is not None and key not in options:
            options[key] = data[key]
    manager = get_job_manager()

    def task(job) -> dict[str, Any]:
        _set_stage(exp_id, "train", done=False, status="running")
        try:
            res = train_model(
                exp_id,
                options=options,
                log=lambda m: job_log(job, m),
                progress=lambda f, m: job_progress(job, max(0.01, min(0.999, f)), m),
                should_stop=lambda: job_should_stop(job),
            )
            _set_stage(exp_id, "train", done=True, status="trained", epoch=res.get("epoch"), epochs=res.get("epochs"), model_path=res.get("model_path"))
            return res
        except JobCancelled:
            _set_stage(exp_id, "train", done=False, status="cancelled")
            raise
        except Exception as exc:
            _set_stage(exp_id, "train", done=False, status="error", error=str(exc))
            job_log(job, f"[ERREUR] {exc}\n{traceback.format_exc()}")
            raise

    job = manager.submit(
        "train",
        f"Entraînement · {meta['name']}",
        task,
        meta={"exp_id": exp_id, "stage": "train", "app_job": True, "epochs": to_int(options.get("epochs") or meta.get("epochs"), 100)},
    )
    return ok({"job": job.to_dict(include_logs=False)})


@router.post("/training/experiments/{exp_id}/auto-train")
async def job_auto_train(exp_id: str, request: Request) -> dict[str, Any]:
    """One-click pipeline: missing preparation stages, then training."""
    data = await json_body(request)
    try:
        meta = ex.read_experiment(exp_id)
    except FileNotFoundError:
        raise HTTPException(404, "Expérience introuvable")
    if get_job_manager().active_for("exp_id", exp_id):
        raise HTTPException(409, "Une tâche est déjà en cours pour cette expérience")
    entries = ex.manifest_entries(exp_id)
    if not entries:
        raise HTTPException(400, "Le jeu de données est vide")
    options = dict(data.get("options") or data or {})
    f0_method = str(data.get("f0_method") or options.get("f0_method") or load_settings().get("default_f0_method") or "harvest").lower()
    skip_done = to_bool(data.get("skip_done"), True)
    exp_dir = ex.exp_dir_for(exp_id)
    version = meta["version"]
    manager = get_job_manager()

    def task(job) -> dict[str, Any]:
        log = lambda m: job_log(job, m)
        total_steps = 5
        step_idx = 0

        def stage_progress(step: int, f: float, m: str) -> None:
            job_progress(job, (step + max(0.0, min(1.0, f))) / total_steps, m)

        try:
            # 1. Preprocess
            slices_path = exp_dir / "slices_manifest.json"
            need_pre = not (skip_done and slices_path.is_file())
            if need_pre:
                _set_stage(exp_id, "preprocess", done=False, status="running")
                log("[Pipeline] Étape 1/5 · Prétraitement")
                res = preprocess_experiment(exp_id, options={}, log=log, progress=lambda f, m: stage_progress(0, f, m), should_stop=lambda: job_should_stop(job))
                _set_stage(exp_id, "preprocess", done=True, status="preprocessed", **res)
            else:
                log("[Pipeline] Étape 1/5 · Prétraitement déjà effectué (ignoré)")
            # 2. F0
            manifest = ex.read_manifest(exp_id)
            n_slices = len(manifest.get("slices", []))
            f0_dir = exp_dir / "2a_f0"
            f0_existing = len(list(f0_dir.glob("*.npy"))) if f0_dir.is_dir() else 0
            need_f0 = not (skip_done and n_slices > 0 and f0_existing >= n_slices)
            if need_f0:
                _set_stage(exp_id, "f0", done=False, status="running", method=f0_method)
                log(f"[Pipeline] Étape 2/5 · Extraction F0 ({f0_method.upper()})")
                fres = extract_f0_files(exp_id, method=f0_method, log=log, progress=lambda f, m: stage_progress(1, f, m), should_stop=lambda: job_should_stop(job))
                _set_stage(exp_id, "f0", done=fres.get("failed", 0) == 0, status="extracted", method=f0_method, **fres)
            else:
                log("[Pipeline] Étape 2/5 · F0 déjà extrait (ignoré)")
            if job_should_stop(job):
                raise JobCancelled()
            # 3. HuBERT features
            feat_dir = exp_dir / ("3_feature256" if version == "v1" else "3_feature768")
            feat_existing = len(list(feat_dir.glob("*.npy"))) if feat_dir.is_dir() else 0
            need_feat = not (skip_done and n_slices > 0 and feat_existing >= n_slices)
            if need_feat:
                _set_stage(exp_id, "features", done=False, status="running", version=version)
                log(f"[Pipeline] Étape 3/5 · Extraction HuBERT {version}")
                hres = extract_features(exp_id, version=version, log=log, progress=lambda f, m: stage_progress(2, f, m), should_stop=lambda: job_should_stop(job))
                _set_stage(exp_id, "features", done=hres.get("failed", 0) == 0, status="extracted", **hres)
            else:
                log("[Pipeline] Étape 3/5 · Caractéristiques déjà extraites (ignoré)")
            if job_should_stop(job):
                raise JobCancelled()
            # 4. Index
            idx_report = exp_dir / "index_report.json"
            need_idx = not (skip_done and idx_report.is_file())
            if need_idx:
                _set_stage(exp_id, "index", done=False, status="running", version=version)
                log("[Pipeline] Étape 4/5 · Construction de l'index FAISS")
                ires = train_index(exp_id, version=version, log=log, progress=lambda f, m: stage_progress(3, m=m, f=f), should_stop=lambda: job_should_stop(job))
                _set_stage(exp_id, "index", done=True, status="indexed", version=version, indexes=[i["filename"] for i in ires.get("indexes", [])])
            else:
                log("[Pipeline] Étape 4/5 · Index déjà construit (ignoré)")
            if job_should_stop(job):
                raise JobCancelled()
            # 5. Train
            _set_stage(exp_id, "train", done=False, status="running")
            log("[Pipeline] Étape 5/5 · Entraînement")
            job_progress(job, 0.8, "Entraînement…")
            tres = train_model(
                exp_id,
                options=options,
                log=log,
                progress=lambda f, m: job_progress(job, 0.8 + 0.199 * max(0.0, min(1.0, f)), m),
                should_stop=lambda: job_should_stop(job),
            )
            _set_stage(exp_id, "train", done=True, status="trained", epoch=tres.get("epoch"), epochs=tres.get("epochs"), model_path=tres.get("model_path"))
            return tres
        except JobCancelled:
            raise
        except Exception as exc:
            log(f"[Pipeline][ERREUR] {exc}\n{traceback.format_exc()}")
            raise

    job = manager.submit("train", f"Pipeline complet · {meta['name']}", task, meta={"exp_id": exp_id, "stage": "pipeline", "app_job": True})
    return ok({"job": job.to_dict(include_logs=False)})
