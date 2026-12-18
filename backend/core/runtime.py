"""Runtime device and system information helpers."""

from __future__ import annotations

import logging
import os
import platform
import socket
from typing import Any

import psutil
import torch

from backend import __version__
from backend.config import get_device_preference, platform_info

logger = logging.getLogger(__name__)


def select_device(preferred: str | None = None) -> tuple[torch.device, bool]:
    """Pick a compute device and whether half precision should be used.

    *preferred* may be "auto", "cpu", "cuda", "cuda:0", "mps" or "float32".
    """
    pref_raw = (preferred or get_device_preference() or "auto").strip().lower()
    force_fp32 = pref_raw == "float32"
    pref = "auto" if force_fp32 else pref_raw
    device: torch.device
    if pref == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    elif pref.startswith("cuda"):
        if not torch.cuda.is_available():
            logger.warning("CUDA demandé mais indisponible; utilisation du CPU")
            device = torch.device("cpu")
        else:
            device = torch.device(pref)
    elif pref == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    is_half = device.type == "cuda" and not force_fp32
    if device.type == "cuda":
        try:
            major, _minor = torch.cuda.get_device_capability(device)
            mem_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
            if mem_gb < 3.5 or major < 6:
                is_half = False
        except Exception:
            is_half = False
    return device, is_half


def apply_cpu_threads() -> int:
    try:
        from backend.config import load_settings

        threads = int(load_settings().get("cpu_threads") or 0)
    except Exception:
        threads = 0
    if threads > 0:
        torch.set_num_threads(threads)
    return torch.get_num_threads()


def gpu_info() -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            try:
                props = torch.cuda.get_device_properties(i)
                gpus.append(
                    {
                        "index": i,
                        "name": props.name,
                        "memory_total": int(props.total_memory),
                        "memory_total_gb": round(props.total_memory / (1024**3), 2),
                        "capability": f"{props.major}.{props.minor}",
                    }
                )
            except Exception:
                continue
    return gpus


def system_info() -> dict[str, Any]:
    device, is_half = select_device()
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(os.path.abspath(os.sep))
    gpus = gpu_info()
    try:
        import onnxruntime as ort

        ort_providers = ort.get_available_providers()
    except Exception:
        ort_providers = []
    info = {
        "app": "RVC Studio",
        "version": __version__,
        "platform": platform_info(),
        "hostname": socket.gethostname(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda if hasattr(torch.version, "cuda") else None,
        "gpus": gpus,
        "device": str(device),
        "dtype": "float16" if is_half else "float32",
        "is_half": is_half,
        "cpu_count": os.cpu_count() or 1,
        "cpu_threads": torch.get_num_threads(),
        "cpu_name": platform.processor() or platform.machine(),
        "ram_total_gb": round(vm.total / (1024**3), 1),
        "ram_available_gb": round(vm.available / (1024**3), 1),
        "disk_free_gb": round(disk.free / (1024**3), 1),
        "onnx_providers": ort_providers,
    }
    return info
