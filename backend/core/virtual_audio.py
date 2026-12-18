"""Windows virtual audio cable helpers (VB-CABLE detection and automatic install)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from backend.config import ASSETS_DIR

Logger = Callable[[str], None]
Progress = Callable[[float, str], None]
StopCheck = Callable[[], bool]

DRIVERS_DIR = ASSETS_DIR / "drivers"
VBCABLE_DIR = DRIVERS_DIR / "vbcable"
VBCABLE_ZIP_NAME = "VBCABLE_Driver_Pack45.zip"
VBCABLE_URL = "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack45.zip"
VBCABLE_PAGE = "https://vb-audio.com/Cable/"


def _is_windows() -> bool:
    return platform.system() == "Windows"


def _run_powershell(script: str, timeout: int = 25) -> str:
    if not _is_windows():
        return ""
    try:
        flags = 0x08000000  # CREATE_NO_WINDOW
        wrapped = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; " + script
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", wrapped],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=flags,
        )
        return proc.stdout or ""
    except Exception:
        return ""


def _parse_json_list(raw: str) -> list[dict[str, Any]]:
    raw = (raw or "").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except Exception:
        return []
    if isinstance(data, dict):
        return [data]
    return data if isinstance(data, list) else []


def list_sound_devices() -> list[dict[str, Any]]:
    """List sound cards and audio endpoints. Works without extra packages."""
    if not _is_windows():
        return []
    devices: list[dict[str, Any]] = []
    raw_cards = _run_powershell(
        "Get-CimInstance Win32_SoundDevice | Select-Object Name,Manufacturer,Status | ConvertTo-Json -Compress"
    )
    for item in _parse_json_list(raw_cards):
        name = str(item.get("Name") or "").strip()
        if not name:
            continue
        devices.append(
            {
                "name": name,
                "kind": "sortie",
                "status": str(item.get("Status") or ""),
                "manufacturer": str(item.get("Manufacturer") or ""),
                "is_virtual": _looks_virtual(name),
            }
        )
    raw_eps = _run_powershell(
        "Get-PnpDevice -Class AudioEndpoint -Status OK -ErrorAction SilentlyContinue | "
        "Select-Object FriendlyName,DeviceID | ConvertTo-Json -Compress"
    )
    seen = {d["name"].lower() for d in devices}
    for item in _parse_json_list(raw_eps):
        name = str(item.get("FriendlyName") or "").strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        devices.append(
            {
                "name": name,
                "kind": "périphérique",
                "status": "OK",
                "manufacturer": "",
                "is_virtual": _looks_virtual(name),
            }
        )
    return devices


def _looks_virtual(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in ("cable", "vb-audio", "vac", "virtual", "voicemeeter"))


def _find_vbcable_installer() -> Path | None:
    for candidate in (
        VBCABLE_DIR / "VBCABLE_Setup_x64.exe",
        DRIVERS_DIR / "VBCABLE_Setup_x64.exe",
    ):
        if candidate.is_file():
            return candidate
    try:
        if DRIVERS_DIR.is_dir():
            for p in DRIVERS_DIR.rglob("VBCABLE_Setup_x64.exe"):
                return p
    except Exception:
        pass
    return None


def status() -> dict[str, Any]:
    windows = _is_windows()
    devices = list_sound_devices() if windows else []
    names = [d["name"].lower() for d in devices]
    cable_input = any("cable input" in n for n in names)
    cable_output = any("cable output" in n for n in names)
    any_cable = cable_input or cable_output or any("vb-audio" in n or "vb cable" in n or "cable" in n for n in names)
    installer = _find_vbcable_installer()
    return {
        "platform": platform.system(),
        "windows": windows,
        "installed": bool(any_cable),
        "cable_input": cable_input,
        "cable_output": cable_output,
        "devices": devices,
        "installer_ready": installer is not None,
        "installer_path": str(installer) if installer else None,
        "download_url": VBCABLE_URL,
        "download_size": 1318877,
        "official_page": VBCABLE_PAGE,
        "instructions": [
            "Installez VB-CABLE (pilote virtuel gratuit de VB-Audio) : le bouton lance le téléchargement puis l’installateur en mode administrateur (fenêtre UAC).",
            "Dans RVC Studio → Temps réel, choisissez « CABLE Input » comme sortie virtuelle (ou dans votre logiciel de streaming / jeu).",
            "Choisissez « CABLE Output » comme entrée du logiciel qui doit recevoir votre voix transformée (OBS, Discord, jeu…).",
            "Votre micro physique reste l’entrée de RVC Studio ; ne sélectionnez pas CABLE Output comme micro d’entrée pour éviter une boucle.",
            "Un redémarrage de Windows est recommandé après l’installation du pilote.",
        ],
    }


def download_driver(
    *,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> Path:
    """Download and extract the official VB-CABLE driver package."""
    from backend.core.assets import download_file

    DRIVERS_DIR.mkdir(parents=True, exist_ok=True)
    installer = _find_vbcable_installer()
    if installer is not None:
        return installer
    zip_path = DRIVERS_DIR / VBCABLE_ZIP_NAME
    if log:
        log("[VB-CABLE] Téléchargement du pilote officiel (1,3 Mo)…")
    if should_stop and should_stop():
        from backend.core.errors import JobCancelled

        raise JobCancelled()

    def cb(frac: float, msg: str) -> None:
        if progress:
            progress(min(0.7, frac * 0.7), msg)

    download_file(VBCABLE_URL, zip_path, log=log, progress=cb, should_stop=should_stop)
    if progress:
        progress(0.78, "Extraction de l’installateur…")
    target = VBCABLE_DIR
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target)
    except zipfile.BadZipFile as exc:
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(f"Archive VB-CABLE invalide: {exc}") from exc
    installer = _find_vbcable_installer()
    if installer is None:
        raise RuntimeError("Installateur VBCABLE_Setup_x64.exe introuvable dans l’archive téléchargée")
    return installer


def install(
    *,
    log: Logger | None = None,
    progress: Progress | None = None,
    should_stop: StopCheck | None = None,
) -> dict[str, Any]:
    """Download VB-CABLE and launch its installer (UAC elevation required)."""
    if not _is_windows():
        raise RuntimeError("L’installation automatique de VB-CABLE est disponible uniquement sous Windows. Utilisez un câble virtuel système (PipeWire, BlackHole, Loopback…).")
    installer = download_driver(log=log, progress=progress, should_stop=should_stop)
    if log:
        log(f"[VB-CABLE] Installateur prêt : {installer}")
    if progress:
        progress(0.85, "Lancement de l’installateur (autorisation administrateur requise)…")
    if should_stop and should_stop():
        from backend.core.errors import JobCancelled

        raise JobCancelled()
    # The official installer needs administrator rights: Start-Process -Verb RunAs shows the UAC prompt.
    ps = (
        "$p = Start-Process -FilePath $env:RVC_VB_EXE -ArgumentList '-i','-h' -Verb RunAs -Wait -PassThru; "
        "Write-Output ('EXIT=' + $p.ExitCode)"
    )
    env = dict(os.environ)
    env["RVC_VB_EXE"] = str(installer)
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("L’installateur VB-CABLE ne répond pas (fenêtre UAC ignorée ?). Relancez-le manuellement : " + str(installer)) from exc
    if log:
        out = (proc.stdout or "").strip()
        if out:
            log(f"[VB-CABLE] {out}")
    if proc.returncode != 0:
        raise RuntimeError(
            "Installation annulée ou autorisation administrateur refusée. Vous pouvez lancer manuellement « "
            + str(installer)
            + " » (clic droit → Exécuter en tant qu’administrateur), puis redémarrer Windows."
        )
    time.sleep(2.0)
    if progress:
        progress(0.95, "Vérification des périphériques audio…")
    st = status()
    if not st["installed"]:
        # Driver installation may need a reboot before the endpoints show up.
        if log:
            log("[VB-CABLE] Le pilote est installé mais les périphériques CABLE Input/Output n’apparaissent pas encore : redémarrez Windows.")
    if progress:
        progress(1.0, "Installation VB-CABLE terminée")
    return {"installed": st["installed"], "reboot_recommended": not st["installed"], "devices": st["devices"]}
