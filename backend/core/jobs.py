"""Background job manager for conversions, training, exports, downloads and separation."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from backend.core.errors import JobCancelled

JOB_RETENTION = 120


@dataclass
class Job:
    id: str
    type: str
    title: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    progress: float = 0.0
    message: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    logs: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self, include_logs: bool = True, log_tail: int = 400) -> dict[str, Any]:
        data = {
            "id": self.id,
            "type": self.type,
            "title": self.title,
            "status": self.status,
            "progress": round(float(self.progress), 4),
            "message": self.message,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "meta": self.meta,
            "logs_count": len(self.logs),
        }
        if include_logs:
            data["logs"] = self.logs[-log_tail:]
        return data


TaskFn = Callable[["Job"], dict[str, Any] | None]


class JobManager:
    def __init__(self, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="rvc-job")
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._lock = threading.RLock()
        self._listeners: list[Callable[[Job], None]] = []

    # -- listeners ----------------------------------------------------------
    def add_listener(self, callback: Callable[[Job], None]) -> None:
        self._listeners.append(callback)

    def _notify(self, job: Job) -> None:
        for cb in list(self._listeners):
            try:
                cb(job)
            except Exception:
                pass

    # -- lifecycle ----------------------------------------------------------
    def submit(self, job_type: str, title: str, fn: TaskFn, meta: dict[str, Any] | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], type=job_type, title=title, meta=meta or {})
        with self._lock:
            self._jobs[job.id] = job
            self._prune_locked()
        self._notify(job)

        def runner() -> None:
            job.status = "running"
            job.started_at = time.time()
            job.message = "Démarrage…"
            self._notify(job)
            try:
                result = fn(job)
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    job.message = "Annulé"
                else:
                    job.status = "completed"
                    job.progress = 1.0
                    job.message = job.message or "Terminé"
                    job.result = result if isinstance(result, dict) else ({"value": result} if result is not None else None)
            except JobCancelled:
                job.status = "cancelled"
                job.message = "Annulé par l'utilisateur"
            except Exception as exc:
                job.status = "failed"
                job.error = str(exc) or type(exc).__name__
                job.message = "Échec"
                job.logs.append("[ERREUR] " + traceback.format_exc())
            finally:
                job.finished_at = time.time()
                self._notify(job)

        self._executor.submit(runner)
        return job

    def _prune_locked(self) -> None:
        if len(self._jobs) <= JOB_RETENTION:
            return
        finished = [jid for jid, j in self._jobs.items() if j.status in ("completed", "failed", "cancelled")]
        for jid in finished[: max(0, len(self._jobs) - JOB_RETENTION)]:
            self._jobs.pop(jid, None)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, job_type: str | None = None, include_logs: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())[::-1]
        if job_type:
            jobs = [j for j in jobs if j.type == job_type]
        return [j.to_dict(include_logs=include_logs) for j in jobs]

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job:
            return False
        if job.status in ("completed", "failed", "cancelled"):
            return False
        job.cancel_event.set()
        if job.status == "queued":
            job.status = "cancelled"
            job.message = "Annulé"
            job.finished_at = time.time()
        self._notify(job)
        return True

    def active_for(self, key: str, value: str) -> Job | None:
        with self._lock:
            for j in self._jobs.values():
                if j.status in ("queued", "running") and str(j.meta.get(key)) == str(value):
                    return j
        return None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


# Helpers used by tasks -----------------------------------------------------
def job_log(job: Job, message: str) -> None:
    text = str(message)
    job.logs.append(text)
    if len(job.logs) > 5000:
        del job.logs[:1000]


def job_progress(job: Job, frac: float, message: str | None = None) -> None:
    try:
        job.progress = max(0.0, min(1.0, float(frac)))
    except Exception:
        pass
    if message:
        job.message = message


def job_should_stop(job: Job) -> bool:
    return job.cancel_event.is_set()


_manager: JobManager | None = None
_manager_lock = threading.Lock()


def get_job_manager() -> JobManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = JobManager(max_workers=2)
        return _manager
