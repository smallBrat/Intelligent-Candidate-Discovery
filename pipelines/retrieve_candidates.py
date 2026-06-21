"""Retrieve top-K candidates for a parsed job rubric using the FAISS index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from app.services.embeddings import EmbeddingService
from app.services.indexer import load_index, load_metadata, retrieve_top_k


def job_rubric_to_text(parsed: Dict[str, Any]) -> str:
    rubric = parsed.get("rubric") or {}
    parts: List[str] = []
    if rubric.get("job_title"):
        parts.append(rubric["job_title"])
    if rubric.get("role_family"):
        parts.append(rubric["role_family"])
    if rubric.get("seniority"):
        parts.append(rubric["seniority"])
    if rubric.get("must_have_skills"):
        parts.append("Must have: " + ", ".join(rubric.get("must_have_skills", [])))
    if rubric.get("preferred_skills"):
        parts.append("Preferred: " + ", ".join(rubric.get("preferred_skills", [])))
    if rubric.get("responsibilities"):
        parts.append("Responsibilities: " + " ; ".join(rubric.get("responsibilities", [])[:5]))
    if rubric.get("source_text"):
        parts.append(rubric.get("source_text")[:800])
    return " | ".join(parts)


def retrieve(index_path: Path, metadata_path: Path, parsed_job_path: Path, top_k: int, model_name: str | None = None) -> List[Dict[str, Any]]:
    index = load_index(index_path)
    metadata = load_metadata(metadata_path)
    with parsed_job_path.open("r", encoding="utf-8") as fh:
        parsed = json.load(fh)

    query_text = job_rubric_to_text(parsed)
    embedder = EmbeddingService(model_name=model_name or "all-MiniLM-L6-v2")
    qvec = embedder.embed_texts([query_text])[0]
    ids, scores = retrieve_top_k(index, qvec, top_k)

    results: List[Dict[str, Any]] = []
    for rank, (idx, score) in enumerate(zip(ids.tolist(), scores.tolist()), start=1):
        if idx < 0 or idx >= len(metadata):
            continue
        entry = metadata[idx]
        results.append({"candidate_id": entry.get("candidate_id"), "rank": rank, "score": float(score), "preview": entry.get("preview")})

    return results


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retrieve top-K candidates for a parsed job rubric")
    parser.add_argument("--index", default="data/index/candidates.index.faiss", help="Path to FAISS index")
    parser.add_argument("--metadata", default="data/index/candidates.metadata.json", help="Path to metadata json")
    parser.add_argument("--parsed-job", required=True, help="Path to parsed job JSON (pipelines/parse_job_description output)")
    parser.add_argument("--top-k", type=int, default=10, help="Number of candidates to retrieve")
    parser.add_argument("--model-name", default="all-MiniLM-L6-v2", help="sentence-transformers model name")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    results = retrieve(Path(args.index), Path(args.metadata), Path(args.parsed_job), args.top_k, model_name=args.model_name)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
