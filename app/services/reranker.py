from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


class RerankerService:
    """Cross-encoder reranker for job–candidate relevance scoring.

    By default uses sentence-transformers CrossEncoder. For tests, pass a custom
    `scorer` callable with signature scorer(pairs: list[list[str]]) -> array-like.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        scorer: Optional[Callable[[List[List[str]]], np.ndarray]] = None,
    ):
        self.model_name = model_name
        self._scorer = scorer
        self._model = None

    def _load_model(self) -> None:
        if self._scorer:
            return
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
            self._scorer = lambda pairs: np.asarray(self._model.predict(pairs), dtype=np.float32)
        except Exception as exc:  # pragma: no cover - external deps
            raise RuntimeError("sentence-transformers CrossEncoder not available; provide a scorer") from exc

    def score_pairs(self, query: str, candidate_texts: Sequence[str]) -> np.ndarray:
        texts = list(candidate_texts)
        if not texts:
            return np.zeros((0,), dtype=np.float32)
        if not self._scorer:
            self._load_model()
        pairs = [[query, text] for text in texts]
        return np.asarray(self._scorer(pairs), dtype=np.float32)

    def rerank_indices(self, query: str, candidate_texts: Sequence[str]) -> List[Tuple[int, float]]:
        """Return (original_index, score) sorted by score descending."""
        scores = self.score_pairs(query, candidate_texts)
        order = np.argsort(-scores)
        return [(int(i), float(scores[i])) for i in order]
