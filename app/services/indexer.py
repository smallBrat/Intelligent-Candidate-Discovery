from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover - require faiss in runtime
    faiss = None  # type: ignore


def build_faiss_index(embeddings: np.ndarray) -> Any:
    if faiss is None:
        raise RuntimeError("faiss not installed")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index(index: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))
    return path


def load_index(path: Path) -> Any:
    if faiss is None:
        raise RuntimeError("faiss not installed")
    return faiss.read_index(str(path))


def save_metadata(metadata: List[Dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def load_metadata(path: Path) -> List[Dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def retrieve_top_k(index: Any, query_vector: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (indices, scores) for top-k nearest neighbors.

    Assumes vectors are normalized and index uses inner-product for cosine.
    """
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)
    distances, indices = index.search(query_vector.astype(np.float32), k)
    return indices[0], distances[0]
