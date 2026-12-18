"""FAISS retrieval helpers for RVC feature indexes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class RetrievalIndex:
    """Wraps a FAISS index and keeps its vectors for weighted top-k blending."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        try:
            import faiss  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("Le paquet 'faiss-cpu' est requis pour la recherche par index") from exc
        self.faiss = faiss
        self.index = faiss.read_index(self.path)
        self.vectors = self.index.reconstruct_n(0, self.index.ntotal).astype(np.float32)
        self.dimension = int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0
        # Try to use several probes when the index is an IVF index.
        try:
            ivf = faiss.extract_index_ivf(self.index)
            if ivf is not None:
                ivf.nprobe = max(1, min(int(getattr(ivf, "nprobe", 1) or 1), 8))
        except Exception:
            pass

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    def search(self, query: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(query, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        k = max(1, min(int(k), max(1, self.ntotal)))
        scores, indices = self.index.search(q, k)
        return scores, indices

    def blend(self, features: np.ndarray, index_rate: float, k: int = 8) -> np.ndarray:
        """Blend retrieved training-set features into *features* (T, D)."""
        if index_rate <= 0 or self.ntotal == 0 or features.size == 0:
            return features
        if self.dimension != features.shape[1]:
            logger.warning(
                "Index dimension %s != feature dimension %s; retrieval skipped",
                self.dimension,
                features.shape[1],
            )
            return features
        q = np.ascontiguousarray(features, dtype=np.float32)
        score, ix = self.search(q, k=k)
        valid = (ix >= 0).all(axis=1)
        if not valid.any():
            return features
        out = q.copy()
        clean_scores = np.maximum(score[valid], 1e-8)
        weight = np.square(1.0 / clean_scores)
        weight_sum = weight.sum(axis=1, keepdims=True)
        weight = weight / np.maximum(weight_sum, 1e-12)
        retrieved = np.sum(self.vectors[ix[valid]] * weight[:, :, None], axis=1)
        out[valid] = retrieved * float(index_rate) + q[valid] * (1.0 - float(index_rate))
        return out.astype(np.float32)

    def close(self) -> None:
        del self.index


class IndexCache:
    """Small LRU cache of loaded retrieval indexes."""

    def __init__(self, max_items: int = 4):
        self.max_items = max_items
        self._items: dict[tuple[str, float], RetrievalIndex] = {}

    def get(self, path: str | Path) -> RetrievalIndex:
        p = Path(path).resolve()
        key = (str(p), p.stat().st_mtime)
        if key in self._items:
            return self._items[key]
        idx = RetrievalIndex(p)
        if len(self._items) >= self.max_items:
            self._items.pop(next(iter(self._items)))
        self._items[key] = idx
        return idx

    def clear(self) -> None:
        self._items.clear()


_INDEX_CACHE = IndexCache()


def load_index(path: str | Path) -> RetrievalIndex:
    return _INDEX_CACHE.get(path)


def clear_index_cache() -> None:
    _INDEX_CACHE.clear()
