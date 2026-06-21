from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.services.reranker import RerankerService
from pipelines.rerank_candidates import rerank_candidates


def _mock_scorer(pairs):
    scores = []
    for query, candidate in pairs:
        # Higher score when candidate mentions retrieval/ranking vs marketing
        score = 0.0
        c = candidate.lower()
        if "retrieval" in c or "ranking" in c or "embedding" in c:
            score += 2.0
        if "marketing" in c:
            score -= 1.0
        scores.append(score + len(set(query.split()) & set(candidate.split())) * 0.01)
    return np.asarray(scores, dtype=np.float32)


def test_reranker_sorting_and_linkage(tmp_path: Path):
    parsed_job = {
        "rubric": {
            "job_title": "Senior AI Engineer",
            "must_have_skills": ["embeddings", "retrieval", "ranking"],
        }
    }
    parsed_path = tmp_path / "job.json"
    parsed_path.write_text(json.dumps(parsed_job), encoding="utf-8")

    candidates_path = tmp_path / "candidates.jsonl"
    records = [
        {"candidate_id": "C_GOOD", "text": {"full_text": "ML engineer built retrieval and ranking systems with embeddings"}},
        {"candidate_id": "C_BAD", "text": {"full_text": "marketing manager curious about ChatGPT"}},
    ]
    with candidates_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    retrieval_results = [
        {"candidate_id": "C_BAD", "rank": 1, "score": 0.9, "preview": "marketing"},
        {"candidate_id": "C_GOOD", "rank": 2, "score": 0.8, "preview": "retrieval"},
    ]

    reranker = RerankerService(scorer=_mock_scorer)
    results = rerank_candidates(parsed_path, candidates_path, retrieval_results, reranker=reranker)

    assert len(results) == 2
    required = {
        "candidate_id",
        "retrieval_rank",
        "retrieval_score",
        "rerank_score",
        "rerank_rank",
        "preview",
    }
    for row in results:
        assert required.issubset(row.keys())

    assert results[0]["candidate_id"] == "C_GOOD"
    assert results[0]["rerank_rank"] == 1
    assert results[1]["candidate_id"] == "C_BAD"
    assert results[0]["rerank_score"] > results[1]["rerank_score"]
    assert results[0]["retrieval_rank"] == 2
    assert results[1]["retrieval_rank"] == 1
