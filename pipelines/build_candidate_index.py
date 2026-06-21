"""Build a FAISS index from normalized candidate JSONL.

Produces:
- data/index/candidates.index.faiss
- data/index/candidates.metadata.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

from app.services.embeddings import EmbeddingService
from app.services.indexer import build_faiss_index, save_index, save_metadata


def iter_normalized_candidates(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def candidate_embedding_text(record: Dict[str, Any]) -> str:
    # Use the normalized `text.full_text` primarily, fall back to concatenated fields
    text = None
    if record.get("text") and record["text"].get("full_text"):
        text = record["text"]["full_text"]
    else:
        parts = [
            record.get("profile", {}).get("headline"),
            record.get("profile", {}).get("summary"),
            "; ".join(record.get("skills", [])) if isinstance(record.get("skills"), list) else None,
        ]
        text = " | ".join([p for p in parts if p])
    return text or ""


def build_index(input_path: Path, output_dir: Path, model_name: str | None = None) -> None:
    records = list(iter_normalized_candidates(input_path))
    ids = [r.get("candidate_id") for r in records]
    texts = [candidate_embedding_text(r) for r in records]

    embedder = EmbeddingService(model_name=model_name or "all-MiniLM-L6-v2")
    embeddings = embedder.embed_texts(texts)

    index = build_faiss_index(embeddings)
    output_dir = output_dir
    index_path = output_dir / "candidates.index.faiss"
    meta_path = output_dir / "candidates.metadata.json"
    save_index(index, index_path)

    metadata = []
    for cid, rec, txt in zip(ids, records, texts):
        metadata.append({"candidate_id": cid, "preview": txt[:400]})
    save_metadata(metadata, meta_path)
    print(f"Saved index -> {index_path}")
    print(f"Saved metadata -> {meta_path}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build candidate FAISS index from normalized JSONL")
    parser.add_argument("--input", required=True, help="Path to normalized candidates JSONL")
    parser.add_argument("--output-dir", default="data/index", help="Directory to write index and metadata")
    parser.add_argument("--model-name", default="all-MiniLM-L6-v2", help="sentence-transformers model name")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    build_index(Path(args.input), Path(args.output_dir), model_name=args.model_name)


if __name__ == "__main__":
    main()
