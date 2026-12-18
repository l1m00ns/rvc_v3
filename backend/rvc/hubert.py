"""ContentVec / HuBERT feature extraction for RVC v1 (256-D) and v2 (768-D)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..config import HUBERT_DIR

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_CACHE: dict[tuple[str, bool], "HubertFeatureExtractor"] = {}


def _import_transformers():
    try:
        from transformers import HubertModel  # type: ignore

        return HubertModel
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Le paquet 'transformers' est requis pour extraire les caractéristiques HuBERT. "
            "Installez les dépendances avec pip install -r requirements.txt"
        ) from exc


class HubertModelWithFinalProj(nn.Module):
    """HubertModel wrapper with the ContentVec projection head.

    We build the model lazily because the base class comes from transformers.
    """

    @staticmethod
    def load(model_dir: Path, dtype: torch.dtype) -> nn.Module:
        HubertModel = _import_transformers()

        class _HubertModelWithFinalProj(HubertModel):  # type: ignore[misc, valid-type]
            def __init__(self, config):
                super().__init__(config)
                self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)

        kwargs_list = [
            {"local_files_only": True, "dtype": dtype},
            {"local_files_only": True, "torch_dtype": dtype},
            {"local_files_only": True},
        ]
        last_error: Exception | None = None
        for kwargs in kwargs_list:
            try:
                model = _HubertModelWithFinalProj.from_pretrained(str(model_dir), **kwargs)
                return model
            except TypeError as exc:
                last_error = exc
                continue
            except Exception as exc:
                last_error = exc
                break
        raise RuntimeError(f"Impossible de charger HuBERT depuis {model_dir}: {last_error}")


class HubertFeatureExtractor:
    """Loads the local HuBERT/ContentVec model and extracts RVC features."""

    def __init__(self, model_dir: Path | None = None, device: str | torch.device = "cpu", is_half: bool = False):
        self.model_dir = Path(model_dir or HUBERT_DIR)
        self.device = torch.device(device)
        self.is_half = bool(is_half) and self.device.type == "cuda"
        if not (self.model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Modèle HuBERT introuvable dans {self.model_dir}. Téléchargez les ressources requises."
            )
        dtype = torch.float16 if self.is_half else torch.float32
        kwargs: dict[str, Any] = {}
        if self.device.type == "cpu" and torch.cuda.is_available():
            # Keep the model on the requested device; dtype stays float32 unless CUDA half requested.
            pass
        self.model = HubertModelWithFinalProj.load(self.model_dir, dtype)
        self.model = self.model.to(self.device)
        if self.is_half:
            self.model = self.model.half()
        else:
            self.model = self.model.float()
        self.model.eval()
        self._has_final_proj = hasattr(self.model, "final_proj")
        if self._has_final_proj:
            w = getattr(self.model.final_proj, "weight", None)
            self._final_proj_loaded = bool(w is not None and torch.any(w != 0).item())
        else:
            self._final_proj_loaded = False
        # Whether the feature extractor expects normalized input (usually false for ContentVec).
        self.normalize_input = False
        try:
            from transformers import AutoFeatureExtractor  # type: ignore

            fe = AutoFeatureExtractor.from_pretrained(str(self.model_dir), local_files_only=True)
            self.normalize_input = bool(getattr(fe, "do_normalize", False))
        except Exception:
            self.normalize_input = False

    @property
    def final_proj_available(self) -> bool:
        return self._has_final_proj and self._final_proj_loaded

    def extract(self, audio: np.ndarray | torch.Tensor, version: str = "v2") -> np.ndarray:
        """Extract features from 16 kHz mono audio.

        Returns a float32 array with shape ``(frames, 256)`` for v1 and
        ``(frames, 768)`` for v2. Frame rate is 50 Hz (hop 320 at 16 kHz).
        """
        version = (version or "v2").lower()
        if version not in ("v1", "v2"):
            raise ValueError(f"Version RVC inconnue: {version}")
        if isinstance(audio, torch.Tensor):
            source = audio.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        else:
            source = torch.from_numpy(np.asarray(audio, dtype=np.float32).reshape(-1))
        if source.numel() == 0:
            return np.zeros((0, 256 if version == "v1" else 768), dtype=np.float32)
        if self.normalize_input and source.numel() > 1:
            source = torch.nn.functional.layer_norm(source, source.shape)
        source = source.unsqueeze(0).to(self.device)
        if self.is_half:
            source = source.half()
        with torch.no_grad():
            if version == "v1":
                outputs = self.model(
                    input_values=source,
                    attention_mask=None,
                    output_hidden_states=True,
                    return_dict=True,
                )
                hidden = outputs.hidden_states[9]
                if self._has_final_proj:
                    feats = self.model.final_proj(hidden)
                else:
                    feats = hidden[..., :256]
            else:
                outputs = self.model(
                    input_values=source,
                    attention_mask=None,
                    output_hidden_states=False,
                    return_dict=True,
                )
                feats = outputs.last_hidden_state
        return feats[0].detach().to(device="cpu", dtype=torch.float32).numpy()

    def extract_tensor(self, source: torch.Tensor, version: str = "v2") -> torch.Tensor:
        """Differentiable extraction for training? Returns detached tensors (inference only)."""
        arr = self.extract(source, version)
        return torch.from_numpy(arr).unsqueeze(0).to(self.device)


def get_hubert(device: str | torch.device = "cpu", is_half: bool = False) -> HubertFeatureExtractor:
    dev = torch.device(device)
    half = bool(is_half) and dev.type == "cuda"
    key = (str(dev), half)
    with _LOCK:
        extractor = _CACHE.get(key)
        if extractor is None:
            extractor = HubertFeatureExtractor(device=dev, is_half=half)
            _CACHE[key] = extractor
        return extractor


def clear_hubert_cache() -> None:
    with _LOCK:
        _CACHE.clear()
