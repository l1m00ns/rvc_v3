"""Catalogue and downloader for runtime assets, pretrained weights and remote models."""

from __future__ import annotations

import io
import json
import os
import shutil
import time
import traceback
import zipfile
from urllib.parse import unquote, urlparse
from pathlib import Path
from typing import Any, Callable

import httpx

from backend.config import (
    ASSETS_DIR,
    HUBERT_DIR,
    INDICES_DIR,
    ONNX_DIR,
    PRETRAINED_V1_DIR,
    PRETRAINED_V2_DIR,
    RMVPE_DIR,
    SEPARATION_DIR,
    WEIGHTS_DIR,
    ensure_dirs,
    hf_endpoint,
)
from backend.core.errors import JobCancelled

Logger = Callable[[str], None]
Progress = Callable[[float, str], None]
StopCheck = Callable[[], bool]

HF_REPO = "lj1995/VoiceConversionWebUI"
VC_MODEL_REPO = "wok000/vcclient_model"

_HUBERT_FILES = [
    ("config.json", "hubert_base/config.json"),
    ("preprocessor_config.json", "hubert_base/preprocessor_config.json"),
    ("pytorch_model.bin", "hubert_base/pytorch_model.bin"),
]

_PRETRAINED_NAMES = [
    "f0G32k.pth", "f0D32k.pth", "G32k.pth", "D32k.pth",
    "f0G40k.pth", "f0D40k.pth", "G40k.pth", "D40k.pth",
    "f0G48k.pth", "f0D48k.pth", "G48k.pth", "D48k.pth",
]

_UVR_MODELS = [
    "UVR-MDX-NET-Inst_HQ_3.onnx",
    "UVR-MDX-NET-Voc_FT.onnx",
    "UVR-MDX-NET-Inst_Main.onnx",
    "Kim_Vocal_2.onnx",
]


def _asset_defs() -> list[dict[str, Any]]:
    defs: list[dict[str, Any]] = [
        {
            "id": "hubert",
            "label": "HuBERT Base (ContentVec)",
            "category": "Base",
            "description": "Extracteur de caractéristiques vocales utilisé par tous les modèles RVC.",
            "required": True,
            "files": [
                {"url": f"{hf_endpoint()}/{HF_REPO}/resolve/main/{remote}", "dest": str(HUBERT_DIR / name), "label": name}
                for name, remote in _HUBERT_FILES
            ],
        },
        {
            "id": "rmvpe",
            "label": "RMVPE (F0)",
            "category": "Base",
            "description": "Estimateur de hauteur de voix haute précision.",
            "required": True,
            "files": [
                {"url": f"{hf_endpoint()}/{HF_REPO}/resolve/main/rmvpe.pt", "dest": str(RMVPE_DIR / "rmvpe.pt"), "label": "rmvpe.pt"},
            ],
        },
        {
            "id": "pretrained_v2",
            "label": "Poids pré-entraînés RVC v2",
            "category": "Entraînement",
            "description": "Générateurs et discriminateurs pré-entraînés (32, 40 et 48 kHz, avec/sans F0).",
            "required": False,
            "files": [
                {"url": f"{hf_endpoint()}/{HF_REPO}/resolve/main/pretrained_v2/{name}", "dest": str(PRETRAINED_V2_DIR / name), "label": name}
                for name in _PRETRAINED_NAMES
            ],
        },
        {
            "id": "pretrained_v1",
            "label": "Poids pré-entraînés RVC v1",
            "category": "Entraînement",
            "description": "Générateurs et discriminateurs pré-entraînés pour la version 1.",
            "required": False,
            "files": [
                {"url": f"{hf_endpoint()}/{HF_REPO}/resolve/main/pretrained/{name}", "dest": str(PRETRAINED_V1_DIR / name), "label": name}
                for name in _PRETRAINED_NAMES
            ],
        },
        {
            "id": "uvr",
            "label": "Modèles de séparation UVR (MDX-Net)",
            "category": "Séparation",
            "description": "Modèles ONNX pour séparer chant et instrumental.",
            "required": False,
            "files": [
                {"url": "", "dest": str(SEPARATION_DIR / name), "label": name}
                for name in _UVR_MODELS
            ],
        },
    ]
    return defs


def asset_status() -> list[dict[str, Any]]:
    ensure_dirs()
    out: list[dict[str, Any]] = []
    for item in _asset_defs():
        files = []
        installed_count = 0
        present_bytes = 0
        for f in item["files"]:
            p = Path(f["dest"])
            exists = p.is_file()
            size = p.stat().st_size if exists else 0
            if exists:
                installed_count += 1
                present_bytes += size
            files.append({"label": f["label"], "path": str(p), "installed": exists, "size_bytes": size if exists else None})
        total = len(files)
        out.append(
            {
                "id": item["id"],
                "label": item["label"],
                "category": item["category"],
                "description": item["description"],
                "required": item["required"],
                "installed": installed_count == total and total > 0,
                "installed_files": installed_count,
                "total_files": total,
                "size_bytes": present_bytes,
                "files": files,
            }
        )
    return out


def download_file(
    url: str,
    dest: Path,
    *,
    expected_size: int | None = None,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> Path:
    """Stream-download *url* into *dest* with resume support and atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.is_file() and dest.stat().st_size > 0 and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    existing = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "RVC-Studio/1.0", "Range": f"bytes={existing}-"} if existing > 0 else {"User-Agent": "RVC-Studio/1.0"}
    t0 = time.time()
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, read=120.0)) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416 and existing > 0:
                # Already complete.
                part.replace(dest)
                return dest
            if resp.status_code not in (200, 206):
                raise RuntimeError(f"Téléchargement impossible ({resp.status_code}) pour {url}")
            if resp.status_code == 200 and existing > 0:
                existing = 0
            total = expected_size
            cl = resp.headers.get("content-length")
            if cl and cl.isdigit():
                total = existing + int(cl)
            mode = "ab" if existing > 0 and resp.status_code == 206 else "wb"
            done = existing
            last_tick = 0.0
            with open(part, mode) as handle:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    if should_stop and should_stop():
                        raise JobCancelled()
                    if not chunk:
                        continue
                    handle.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if progress and now - last_tick > 0.4:
                        last_tick = now
                        frac = (done / total) if total else min(0.99, done / max(1, done + 1e6))
                        mbps = done / max(0.001, now - t0) / (1024 * 1024)
                        progress(min(0.99, frac), f"{dest.name}: {done / 1048576:.1f}/{total / 1048576:.1f} Mo" if total else f"{dest.name}: {done / 1048576:.1f} Mo")
                        if log:
                            log(f"[Téléchargement] {dest.name} · {done / 1048576:.1f} Mo · {mbps:.2f} Mo/s")
    if expected_size and part.stat().st_size != expected_size:
        raise RuntimeError(f"Taille inattendue pour {dest.name}: {part.stat().st_size} != {expected_size}")
    part.replace(dest)
    if log:
        log(f"[Téléchargement] {dest.name} terminé ({dest.stat().st_size / 1048576:.1f} Mo)")
    return dest


def _download_uvr_model(
    filename: str,
    log: Logger | None,
    progress: Progress | None,
    should_stop: StopCheck | None,
) -> Path:
    dest = SEPARATION_DIR / filename
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    # audio-separator resolves the official model URL from its archive index.
    from audio_separator.separator import Separator

    if should_stop and should_stop():
        raise JobCancelled()
    sep = Separator(
        output_dir=str((SEPARATION_DIR / "_tmp").resolve()),
        model_file_dir=str(SEPARATION_DIR.resolve()),
        output_format="WAV",
        log_level=40,
    )
    sep.load_model(model_filename=filename)
    if not dest.is_file():
        # Some versions store the downloaded file under a slightly different name.
        candidates = sorted(SEPARATION_DIR.glob(f"{Path(filename).stem}*"))
        candidates = [c for c in candidates if c.is_file()]
        if candidates:
            candidates[0].replace(dest)
    if not dest.is_file():
        raise RuntimeError(f"Le modèle UVR {filename} n'a pas pu être installé")
    return dest


def download_asset(
    asset_id: str,
    *,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    ensure_dirs()
    defs = {d["id"]: d for d in _asset_defs()}
    if asset_id not in defs:
        raise ValueError(f"Ressource inconnue: {asset_id}")
    item = defs[asset_id]
    files = item["files"]
    if asset_id == "uvr":
        # Models are downloaded on demand by the separator; only fetch the default one here.
        files = [f for f in files if f["label"] == _UVR_MODELS[0]]
    installed = []
    for idx, f in enumerate(files):
        if should_stop and should_stop():
            raise JobCancelled()
        dest = Path(f["dest"])
        if dest.is_file() and dest.stat().st_size > 0:
            installed.append(str(dest))
            if progress:
                progress((idx + 1) / len(files), f"{dest.name} déjà installé")
            continue
        if log:
            log(f"[Ressources] Téléchargement de {f['label']} ({idx + 1}/{len(files)})…")

        def file_progress(frac: float, _msg: str, _idx=idx) -> None:
            if progress:
                progress(min(0.99, (_idx + max(0.0, min(1.0, frac))) / len(files)), f"{dest.name}")

        try:
            if asset_id == "uvr":
                _download_uvr_model(f["label"], log, file_progress, should_stop)
            else:
                download_file(f["url"], dest, log=log, progress=file_progress, should_stop=should_stop)
            installed.append(str(dest))
        except JobCancelled:
            raise
        except Exception as exc:
            # One missing variant (for example an optional sample-rate variant) must not abort the whole pack.
            if log:
                log(f"[Ressources][Avertissement] Échec pour {f['label']}: {exc}")
    if not installed:
        raise RuntimeError(f"Aucun fichier n'a pu être installé pour {item['label']}")
    if progress:
        progress(1.0, f"{item['label']} installé ({len(installed)}/{len(files)} fichiers)")
    return {"id": asset_id, "installed_files": installed, "count": len(installed)}


# ----------------------------------------------------------- remote catalogue
_TREE_CACHE: dict[str, Any] = {"ts": 0.0, "data": {}}


def _hf_tree(path: str, recursive: bool = False) -> list[dict[str, Any]]:
    url = f"{hf_endpoint()}/api/models/{VC_MODEL_REPO}/tree/main/{path.strip('/')}"
    if recursive:
        url += "?recursive=true"
    with httpx.Client(follow_redirects=True, timeout=30.0, headers={"User-Agent": "RVC-Studio/1.0"}) as client:
        resp = client.get(url)
        if resp.status_code != 200:
            raise RuntimeError(f"API Hugging Face: {resp.status_code}")
        data = resp.json()
        return data if isinstance(data, list) else []


def list_remote_models(refresh: bool = False) -> list[dict[str, Any]]:
    """Browse the official VCClient model repository (wok000/vcclient_model)."""
    now = time.time()
    if not refresh and _TREE_CACHE["data"] and now - _TREE_CACHE["ts"] < 600:
        return _TREE_CACHE["data"]["models"]
    all_entries: list[dict[str, Any]] = []
    errors: list[str] = []
    for root in ("rvc", "rvc_v2_alpha", "rvc_v2_chihaya_jinja", "v2.1"):
        try:
            entries = _hf_tree(root, recursive=True)
        except Exception as exc:
            errors.append(f"{root}: {exc}")
            continue
        for e in entries:
            if e.get("type") == "file":
                all_entries.append(e)
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in all_entries:
        p = str(e.get("path") or "")
        low = p.lower()
        if not low.endswith((".pth", ".onnx", ".index", ".yaml", ".json")):
            continue
        if low.endswith((".json", ".yaml")) and "sample" in low:
            continue
        parent = p.rsplit("/", 1)[0] if "/" in p else ""
        groups.setdefault(parent, []).append(e)
    models: list[dict[str, Any]] = []
    for parent, entries in sorted(groups.items()):
        pth = [e for e in entries if str(e["path"]).lower().endswith(".pth")]
        onnx_files = [e for e in entries if str(e["path"]).lower().endswith(".onnx")]
        indexes = [e for e in entries if str(e["path"]).lower().endswith(".index")]
        meta = [e for e in entries if str(e["path"]).lower().endswith((".json", ".yaml"))]
        if not pth and not onnx_files and not indexes and not meta:
            continue
        models.append(
            {
                "id": parent,
                "name": parent.rsplit("/", 1)[-1],
                "category": parent.split("/", 1)[0],
                "files": [{"path": e["path"], "size": e.get("size")} for e in entries],
                "has_pth": bool(pth),
                "has_onnx": bool(onnx_files),
                "has_index": bool(indexes),
                "size_bytes": sum(int(e.get("size") or 0) for e in entries),
            }
        )
    _TREE_CACHE["data"] = {"models": models, "errors": errors}
    _TREE_CACHE["ts"] = now
    return models


def download_remote_model(
    model_id: str,
    *,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    """Download all usable files of a remote model directory into local assets."""
    ensure_dirs()
    model_id = model_id.strip("/")
    if ".." in model_id or not model_id:
        raise ValueError("Identifiant de modèle distant invalide")
    entries = [e for e in _hf_tree(model_id, recursive=True) if e.get("type") == "file"]
    wanted = [e for e in entries if str(e.get("path", "")).lower().endswith((".pth", ".onnx", ".index"))]
    if not wanted:
        raise RuntimeError("Aucun fichier de modèle (.pth/.onnx/.index) dans ce dossier distant")
    downloaded: list[dict[str, Any]] = []
    for idx, e in enumerate(wanted):
        if should_stop and should_stop():
            raise JobCancelled()
        remote = str(e["path"])
        name = remote.rsplit("/", 1)[-1]
        low = remote.lower()
        if low.endswith(".pth"):
            dest = WEIGHTS_DIR / name
        elif low.endswith(".onnx"):
            dest = ONNX_DIR / name
        else:
            dest = INDICES_DIR / name
        url = f"{hf_endpoint()}/{VC_MODEL_REPO}/resolve/main/{remote}"
        size = int(e.get("size") or 0) or None
        if log:
            log(f"[Catalogue] {name} ({idx + 1}/{len(wanted)})…")

        def cb(frac: float, _msg: str, _idx=idx) -> None:
            if progress:
                progress(min(0.99, (_idx + max(0.0, min(1.0, frac))) / len(wanted)), f"{name}")

        download_file(url, dest, expected_size=size, log=log, progress=cb, should_stop=should_stop)
        downloaded.append({"filename": name, "path": str(dest), "kind": dest.suffix.lstrip("."), "size_bytes": dest.stat().st_size})
    if progress:
        progress(1.0, f"{len(downloaded)} fichier(s) téléchargé(s)")
    return {"id": model_id, "files": downloaded}


# ------------------------------------------------- Hugging Face smart import
_HF_ALLOWED = (".pth", ".onnx", ".index")


def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": "RVC-Studio/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def parse_hf_url(url: str) -> dict[str, Any]:
    """Parse a Hugging Face URL (repo, tree, blob) or ``owner/repo`` shorthand."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Lien Hugging Face vide")
    raw = raw.split("?", 1)[0].split("#", 1)[0].rstrip("/")
    repo_type = "model"
    revision = "main"
    path = ""
    single_file: str | None = None
    if raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        host = parsed.netloc.lower()
        if not any(h in host for h in ("huggingface.co", "hf.co", "hf-mirror.com")):
            raise ValueError("Lien invalide : indiquez une adresse huggingface.co")
        parts = [unquote(p) for p in parsed.path.split("/") if p]
        if parts and parts[0] in ("datasets", "spaces"):
            repo_type = "dataset" if parts[0] == "datasets" else "space"
            parts = parts[1:]
        if len(parts) < 2:
            raise ValueError("Lien incomplet : attendu huggingface.co/proprietaire/modele")
        repo = "/".join(parts[:2])
        rest = parts[2:]
        if len(rest) >= 1 and rest[0] in ("tree", "blob", "resolve"):
            kind = rest[0]
            revision = rest[1] if len(rest) >= 2 and rest[1] else "main"
            sub = rest[2:]
            if kind == "blob" and sub:
                path = "/".join(sub[:-1])
                single_file = sub[-1]
            else:
                path = "/".join(sub)
        elif rest:
            path = "/".join(rest)
    else:
        parts = [p for p in raw.split("/") if p]
        if len(parts) < 2:
            raise ValueError("Format attendu : https://huggingface.co/proprietaire/modele")
        repo = "/".join(parts[:2])
        path = "/".join(parts[2:])
    if repo_type == "space":
        raise ValueError("Les Spaces Hugging Face ne contiennent pas de modèles de voix")
    return {
        "input": url,
        "repo": repo,
        "repo_type": repo_type,
        "revision": revision or "main",
        "path": path.strip("/"),
        "single_file": single_file,
    }


def _hf_tree(repo: str, repo_type: str, revision: str, path: str, recursive: bool) -> list[dict[str, Any]]:
    base = hf_endpoint()
    prefix = "datasets/" if repo_type == "dataset" else ""
    clean = path.strip("/")
    url = f"{base}/api/{prefix}models/{repo}/tree/{revision}"
    if clean:
        url += f"/{clean}"
    if recursive:
        url += "?recursive=true"
    with httpx.Client(follow_redirects=True, timeout=40.0, headers=_hf_headers()) as client:
        resp = client.get(url)
        if resp.status_code == 404:
            raise ValueError(f"Dépôt ou dossier introuvable sur Hugging Face ({repo}/{clean or revision})")
        if resp.status_code == 401:
            raise ValueError("Dépôt privé : définissez la variable d'environnement HF_TOKEN avant de lancer RVC Studio")
        if resp.status_code != 200:
            raise RuntimeError(f"API Hugging Face: HTTP {resp.status_code}")
        data = resp.json()
        return data if isinstance(data, list) else []


def inspect_hf_url(url: str) -> dict[str, Any]:
    """Detect voice models (.pth/.onnx/.index) inside a Hugging Face repository or folder link."""
    info = parse_hf_url(url)
    entries: list[dict[str, Any]] = []
    if info["single_file"]:
        entries = [{"type": "file", "path": f"{info['path']}/{info['single_file']}".strip("/"), "size": None}]
    else:
        raw_entries = _hf_tree(info["repo"], info["repo_type"], info["revision"], info["path"], recursive=True)
        root_prefix = info["path"].strip("/")
        for e in raw_entries:
            if e.get("type") != "file":
                continue
            p = str(e.get("path") or "").lstrip("/")
            # The HF tree API already returns paths relative to the repo root; some
            # mirrors return paths relative to the requested folder, so normalise.
            if root_prefix and not p.startswith(root_prefix + "/") and p != root_prefix:
                full = f"{root_prefix}/{p}"
            else:
                full = p
            entries.append({"type": "file", "path": full, "size": e.get("size")})
    files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for e in entries:
        p = str(e.get("path") or "").strip("/")
        low = p.lower()
        base = p.rsplit("/", 1)[-1]
        if not base or base.startswith(".") or base in seen:
            continue
        if not low.endswith(_HF_ALLOWED):
            continue
        seen.add(base)
        # Skip obvious non-voice helper files when a repo also ships scripts/assets.
        files.append(
            {
                "path": p,
                "filename": base,
                "kind": Path(base).suffix.lstrip(".").lower(),
                "size": e.get("size"),
                "folder": p.rsplit("/", 1)[0] if "/" in p else "",
            }
        )
    files.sort(key=lambda f: (f["folder"], f["kind"], f["filename"].lower()))
    total_size = sum(int(f.get("size") or 0) for f in files)
    return {**info, "files": files, "count": len(files), "total_size": total_size}


def download_hf_url(
    url: str,
    selected_paths: list[str] | None = None,
    *,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    """Download detected models from any Hugging Face link into the local library."""
    ensure_dirs()
    info = inspect_hf_url(url)
    files = info["files"]
    if selected_paths:
        wanted = set(selected_paths)
        chosen = [f for f in files if f["path"] in wanted or f["filename"] in wanted]
    else:
        chosen = files
    if not chosen:
        raise RuntimeError("Aucun modèle de voix (.pth / .onnx / .index) détecté dans ce lien Hugging Face")
    base = hf_endpoint()
    prefix = "datasets/" if info["repo_type"] == "dataset" else ""
    downloaded: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for idx, f in enumerate(chosen):
        if should_stop and should_stop():
            raise JobCancelled()
        if f["kind"] == "pth":
            dest_dir = WEIGHTS_DIR
        elif f["kind"] == "onnx":
            dest_dir = ONNX_DIR
        else:
            dest_dir = INDICES_DIR
        dest = _unique_dest(dest_dir, f["filename"])
        remote_url = f"{base}/{prefix}{info['repo']}/resolve/{info['revision']}/{f['path']}"
        if log:
            log(f"[Hugging Face] {f['path']} ({idx + 1}/{len(chosen)})…")

        def cb(frac: float, _msg: str, _idx=idx) -> None:
            if progress:
                progress(min(0.99, (_idx + max(0.0, min(1.0, frac))) / len(chosen)), f"{f['filename']}")

        try:
            size = int(f["size"]) if f.get("size") else None
            download_file(remote_url, dest, expected_size=size, log=log, progress=cb, should_stop=should_stop)
            downloaded.append({
                "filename": dest.name,
                "source_path": f["path"],
                "kind": f["kind"],
                "path": str(dest),
                "size_bytes": dest.stat().st_size,
            })
        except JobCancelled:
            raise
        except Exception as exc:
            failed.append({"path": f["path"], "error": str(exc)})
            if log:
                log(f"[Hugging Face][Erreur] {f['path']}: {exc}")
    if not downloaded:
        raise RuntimeError("Aucun fichier n'a pu être téléchargé" + (f" ({failed[0]['error']})" if failed else ""))
    if progress:
        progress(1.0, f"{len(downloaded)} modèle(s) importé(s)")
    return {"repo": info["repo"], "url": url, "downloaded": downloaded, "failed": failed, "count": len(downloaded)}


def _unique_dest(directory: Path, filename: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem, suffix = candidate.stem, candidate.suffix
    n = 2
    while (directory / f"{stem}_{n}{suffix}").exists():
        n += 1
    return directory / f"{stem}_{n}{suffix}"


# ------------------------------------------ Camera Studio ONNX models (lazy)
CAMERA_DIR = ASSETS_DIR / "camera"

_CAMERA_MODELS: list[dict[str, Any]] = [
    {
        "filename": "inswapper_128.onnx",
        "label": "InSwapper 128 (échange de visage)",
        "url": "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
        "expected_size": 554253681,
    },
    {
        "filename": "det_10g.onnx",
        "label": "SCRFD 10G (détection de visage)",
        "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        "archive_member": "det_10g.onnx",
        "expected_zip_size": 288621354,
    },
    {
        "filename": "w600k_r50.onnx",
        "label": "ArcFace R50 (identité)",
        "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        "archive_member": "w600k_r50.onnx",
        "expected_zip_size": 288621354,
    },
]


def camera_models_status() -> list[dict[str, Any]]:
    out = []
    for m in _CAMERA_MODELS:
        p = CAMERA_DIR / m["filename"]
        out.append(
            {
                "filename": m["filename"],
                "label": m["label"],
                "installed": p.is_file() and p.stat().st_size > 1024 * 1024,
                "size_bytes": p.stat().st_size if p.is_file() else None,
                "expected_size": m.get("expected_size"),
            }
        )
    return out


def ensure_camera_models(
    *,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> list[str]:
    """Download the ONNX face-swap models on first use (about 840 MB, once)."""
    CAMERA_DIR.mkdir(parents=True, exist_ok=True)
    total = len(_CAMERA_MODELS)
    zip_path: Path | None = None
    installed: list[str] = []
    for idx, m in enumerate(_CAMERA_MODELS):
        if should_stop and should_stop():
            raise JobCancelled()
        dest = CAMERA_DIR / m["filename"]
        if dest.is_file() and dest.stat().st_size > 1024 * 1024:
            installed.append(str(dest))
            if progress:
                progress((idx + 1) / total, f"{m['filename']} déjà installé")
            continue
        if log:
            log(f"[Caméra] Téléchargement de {m['label']} ({idx + 1}/{total})…")

        def cb(frac: float, _msg: str, _idx=idx) -> None:
            if progress:
                progress(min(0.99, (_idx + max(0.0, min(1.0, frac))) / total), f"{m['filename']}")

        member = m.get("archive_member")
        if member:
            if zip_path is None or not zip_path.is_file():
                zip_path = CAMERA_DIR / "_buffalo_l.zip"
                download_file(m["url"], zip_path, expected_size=m.get("expected_zip_size"), log=log, progress=cb, should_stop=should_stop)
            if log:
                log(f"[Caméra] Extraction de {member}…")
            with zipfile.ZipFile(zip_path) as zf:
                matches = [n for n in zf.namelist() if n.rsplit("/", 1)[-1] == member]
                if not matches:
                    raise RuntimeError(f"{member} introuvable dans buffalo_l.zip")
                tmp = dest.with_suffix(dest.suffix + ".part")
                with zf.open(matches[0]) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                tmp.replace(dest)
            if progress:
                progress((idx + 1) / total, f"{member} extrait")
        else:
            download_file(m["url"], dest, expected_size=m.get("expected_size"), log=log, progress=cb, should_stop=should_stop)
        installed.append(str(dest))
    # Clean the archive once every member is extracted.
    try:
        if zip_path and zip_path.is_file() and all((CAMERA_DIR / m["filename"]).is_file() for m in _CAMERA_MODELS):
            zip_path.unlink()
    except OSError:
        pass
    if progress:
        progress(1.0, "Modèles Caméra installés")
    return installed
