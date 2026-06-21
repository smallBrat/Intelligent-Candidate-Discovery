from __future__ import annotations

import json
import numpy as np
from pathlib import Path

from app.services.embeddings import EmbeddingService
from app.services.indexer import build_faiss_index, save_index, save_metadata, load_index, load_metadata, retrieve_top_k


def _mock_embedder(texts):
    # deterministic small embeddings: sum of char codes mod 100 mapped to 3-dim
    vecs = []
    for t in texts:
        s = sum(ord(c) for c in t) % 100
        vecs.append([float((s + i) % 17) for i in range(3)])
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def test_embedding_text_and_retrieval(tmp_path: Path):
    # two fake candidates
    records = [
        {"candidate_id": "C1", "text": {"full_text": "python faiss embeddings"}},
        {"candidate_id": "C2", "text": {"full_text": "java backend systems"}},
    ]

    texts = [r["text"]["full_text"] for r in records]
    emb_svc = EmbeddingService(embedder=_mock_embedder)
    embeddings = emb_svc.embed_texts(texts)

    index = build_faiss_index(embeddings)

    index_path = tmp_path / "cand.index"
    meta_path = tmp_path / "cand.meta.json"
    save_index(index, index_path)
    metadata = [{"candidate_id": r["candidate_id"], "preview": r["text"]["full_text"]} for r in records]
    save_metadata(metadata, meta_path)

    # load and query
    idx = load_index(index_path)
    meta = load_metadata(meta_path)
    qvec = emb_svc.embed_texts(["python embeddings"])[0]
    ids, scores = retrieve_top_k(idx, qvec, 2)
    # ensure ids are valid and map to metadata candidate ids
    assert len(ids) == 2
    assert meta[ids[0]]["candidate_id"] in {"C1", "C2"}
