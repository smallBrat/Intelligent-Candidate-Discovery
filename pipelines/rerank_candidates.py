"""Rerank top-K retrieved candidates with a cross-encoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from app.services.reranker import RerankerService
from pipelines.build_candidate_index import candidate_embedding_text, iter_normalized_candidates
from pipelines.retrieve_candidates import job_rubric_to_text, retrieve


def load_candidate_text_map(candidates_path: Path, candidate_ids: List[str]) -> Dict[str, str]:
    wanted = set(candidate_ids)
    texts: Dict[str, str] = {}
    for record in iter_normalized_candidates(candidates_path):
        cid = record.get("candidate_id")
        if cid in wanted:
            texts[cid] = candidate_embedding_text(record)
            if len(texts) == len(wanted):
                break
    missing = wanted - texts.keys()
    if missing:
        raise ValueError(f"Could not find candidate text for ids: {sorted(missing)}")
    return texts


def load_retrieval_results(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("retrieval results JSON must be a list")
    return data


def rerank_candidates(
    parsed_job_path: Path,
    candidates_path: Path,
    retrieval_results: List[Dict[str, Any]],
    rerank_model: str | None = None,
    reranker: RerankerService | None = None,
) -> List[Dict[str, Any]]:
    with parsed_job_path.open("r", encoding="utf-8") as fh:
        parsed = json.load(fh)

    query_text = job_rubric_to_text(parsed)
    candidate_ids = [r["candidate_id"] for r in retrieval_results]
    id_to_text = load_candidate_text_map(candidates_path, candidate_ids)
    candidate_texts = [id_to_text[cid] for cid in candidate_ids]

    svc = reranker or RerankerService(model_name=rerank_model or "cross-encoder/ms-marco-MiniLM-L-6-v2")
    rerank_scores = svc.score_pairs(query_text, candidate_texts)

    enriched: List[Dict[str, Any]] = []
    for ret, score, text in zip(retrieval_results, rerank_scores.tolist(), candidate_texts):
        preview = ret.get("preview") or text[:400]
        enriched.append(
            {
                "candidate_id": ret["candidate_id"],
                "retrieval_rank": ret.get("rank"),
                "retrieval_score": float(ret.get("score", 0.0)),
                "rerank_score": float(score),
                "preview": preview,
            }
        )

    enriched.sort(key=lambda row: row["rerank_score"], reverse=True)
    for rank, row in enumerate(enriched, start=1):
        row["rerank_rank"] = rank
    return enriched


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rerank retrieved candidates with a cross-encoder")
    parser.add_argument("--parsed-job", required=True, help="Path to parsed job rubric JSON")
    parser.add_argument(
        "--candidates",
        default="data/processed/candidates.normalized.sample.jsonl",
        help="Normalized candidates JSONL for full candidate text",
    )
    parser.add_argument(
        "--retrieval-results",
        default=None,
        help="Optional JSON file from retrieve_candidates; if omitted, retrieval runs internally",
    )
    parser.add_argument("--index", default="data/index/candidates.index.faiss", help="FAISS index path")
    parser.add_argument("--metadata", default="data/index/candidates.metadata.json", help="Metadata JSON path")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K candidates to retrieve when not passing --retrieval-results")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2", help="Bi-encoder model for retrieval")
    parser.add_argument(
        "--rerank-model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="Cross-encoder model for reranking",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    parsed_job_path = Path(args.parsed_job)
    candidates_path = Path(args.candidates)

    if args.retrieval_results:
        retrieval_results = load_retrieval_results(Path(args.retrieval_results))
    else:
        retrieval_results = retrieve(
            Path(args.index),
            Path(args.metadata),
            parsed_job_path,
            args.top_k,
            model_name=args.embedding_model,
        )

    results = rerank_candidates(
        parsed_job_path,
        candidates_path,
        retrieval_results,
        rerank_model=args.rerank_model,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
