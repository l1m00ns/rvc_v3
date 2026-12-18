"""FastAPI application entry point for RVC Studio."""

from __future__ import annotations

import logging
import mimetypes
import os
import sys
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import __version__
from backend.config import (
    FRONTEND_DIST,
    OUTPUTS_DIR,
    ROOT,
    ensure_dirs,
    load_settings,
)
from backend.core.errors import AppError
from backend.core.runtime import apply_cpu_threads

logger = logging.getLogger("rvc_studio")

APP_START = time.time()


def _setup_paths() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_dirs()
    try:
        from backend.core.models import load_registry, save_registry

        registry = load_registry()
        save_registry(registry)
    except Exception:
        logger.exception("Initialisation du registre impossible")
    try:
        apply_cpu_threads()
    except Exception:
        pass
    try:
        from backend.core.audio import ensure_ffmpeg_in_path

        ensure_ffmpeg_in_path()
    except Exception:
        pass
    # Startup dependency audit (fast, does not import heavy modules).
    try:
        from backend.core.deps import check_all

        checks = check_all()
        missing = [c["label"] for c in checks if not c["installed"] and not c["optional"]]
        if missing:
            logger.warning("Dépendances manquantes : %s", ", ".join(missing))
        else:
            logger.info("Toutes les dépendances requises sont présentes")
        app.state.deps_status = checks
    except Exception:
        logger.exception("Vérification des dépendances impossible")
    logger.info("RVC Studio %s prêt (racine: %s)", __version__, ROOT)
    yield
    try:
        from backend.core.jobs import get_job_manager

        get_job_manager().shutdown()
    except Exception:
        pass


def create_app() -> FastAPI:
    _setup_paths()
    ensure_dirs()
    app = FastAPI(
        title="RVC Studio",
        description="Suite de conversion vocale RVC (WebUI + VCClient) — backend Python complet",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Exception handlers -----------------------------------------------------
    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError):
        return JSONResponse(status_code=exc.status_code, content={"ok": False, "error": str(exc), "detail": str(exc)})

    @app.exception_handler(FileNotFoundError)
    async def not_found_handler(request: Request, exc: FileNotFoundError):
        return JSONResponse(status_code=404, content={"ok": False, "error": str(exc) or "Introuvable", "detail": str(exc) or "Introuvable"})

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"ok": False, "error": str(exc), "detail": str(exc)})

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        logger.error("Erreur non gérée sur %s: %s\n%s", request.url.path, exc, traceback.format_exc())
        return JSONResponse(status_code=500, content={"ok": False, "error": f"Erreur interne: {exc}", "detail": str(exc)})

    # Routers ----------------------------------------------------------------
    from backend.api import conversion, features, models, realtime_ws, system, training

    app.include_router(system.router, prefix="/api", tags=["system"])
    app.include_router(models.router, prefix="/api", tags=["models"])
    app.include_router(conversion.router, prefix="/api", tags=["conversion"])
    app.include_router(training.router, prefix="/api", tags=["training"])
    app.include_router(features.router, prefix="/api", tags=["features"])
    app.include_router(features.ws_router, tags=["camera"])
    app.include_router(realtime_ws.router, tags=["realtime"])

    @app.get("/api/info")
    async def api_info():
        return {"ok": True, "app": "RVC Studio", "version": __version__, "uptime": round(time.time() - APP_START, 1)}

    # Static files: outputs (audio results) ----------------------------------
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/files", StaticFiles(directory=str(OUTPUTS_DIR)), name="files")

    # Static frontend (built by Vite) ----------------------------------------
    dist = Path(FRONTEND_DIST)
    assets_dir = dist / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str):
        if full_path.startswith("api/") or full_path.startswith("ws/"):
            return JSONResponse(status_code=404, content={"ok": False, "error": "Route API inconnue"})
        index = dist / "index.html"
        if index.is_file():
            candidate = (dist / full_path).resolve()
            try:
                if full_path and candidate.is_file() and dist.resolve() in candidate.parents:
                    media_type, _ = mimetypes.guess_type(str(candidate))
                    return FileResponse(str(candidate), media_type=media_type)
            except Exception:
                pass
            return FileResponse(str(index), media_type="text/html")
        return JSONResponse(
            {
                "ok": True,
                "app": "RVC Studio",
                "version": __version__,
                "message": "Backend actif. Interface non compilée : lancez `npm run build` ou utilisez le mode développement Vite.",
                "api": "/api/health",
                "docs": "/docs",
            }
        )

    return app


app = create_app()


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    host = os.environ.get("RVC_HOST", "127.0.0.1")
    port = int(os.environ.get("RVC_PORT", "7865"))
    uvicorn.run("backend.main:app", host=host, port=port, log_level="info", reload=False)


if __name__ == "__main__":
    main()
