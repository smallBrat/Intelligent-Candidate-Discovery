from __future__ import annotations

from typing import Callable, Iterable, List, Optional

import numpy as np


class EmbeddingService:
    """Simple pluggable embedding service.

    By default uses sentence-transformers when available. For tests or CI the
    caller may pass a custom `embedder` callable with signature
    embedder(texts: list[str]) -> np.ndarray.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", embedder: Optional[Callable[[List[str]], np.ndarray]] = None):
        self.model_name = model_name
        self._embedder = embedder
        self._model = None

    def _load_model(self):
        if self._embedder:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            # set to CPU by default; model handles device selection
            self._embedder = lambda texts: self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        except Exception as exc:  # pragma: no cover - external deps
            raise RuntimeError("sentence-transformers not available; provide an embedder") from exc

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        texts_list = list(texts)
        if not texts_list:
            return np.zeros((0, 0), dtype=np.float32)
        if not self._embedder:
            self._load_model()
        embeddings = self._embedder(texts_list)
        arr = np.asarray(embeddings, dtype=np.float32)
        # normalize to unit length for cosine-sim via inner-product
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms
        return arr
