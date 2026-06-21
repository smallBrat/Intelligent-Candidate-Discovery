"""Normalize raw candidate data into a processed JSONL artifact."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Iterable

from app.services.normalization import normalize_candidate_record


def iter_raw_records(input_path: Path) -> Iterable[dict[str, Any]]:
    if input_path.suffix == ".gz":
        with gzip.open(input_path, "rt", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    with input_path.open("r", encoding="utf-8") as handle:
        content = handle.read().strip()
        if not content:
            return
        if content.startswith("["):
            for item in json.loads(content):
                yield item
            return
        for line in content.splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)


def process_candidates(input_path: Path, output_path: Path, reference_date: str | None = None) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parsed_reference_date = None
    if reference_date:
        parsed_reference_date = __import__("datetime").datetime.fromisoformat(reference_date).date()

    count = 0
    with output_path.open("w", encoding="utf-8") as output_handle:
        for raw_record in iter_raw_records(input_path):
            normalized = normalize_candidate_record(raw_record, reference_date=parsed_reference_date)
            output_handle.write(normalized.model_dump_json())
            output_handle.write("\n")
            count += 1
    return count


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Normalize Redrob candidate data into JSONL.")
    parser.add_argument("--input", required=True, help="Path to candidates.jsonl, candidates.jsonl.gz, or JSON array")
    parser.add_argument(
        "--output",
        default="data/processed/candidates.normalized.jsonl",
        help="Output JSONL path for normalized candidate records",
    )
    parser.add_argument(
        "--reference-date",
        default=None,
        help="Optional ISO date used for relative signal calculations (for deterministic runs)",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    processed_count = process_candidates(Path(args.input), Path(args.output), reference_date=args.reference_date)
    print(f"Processed {processed_count} candidate records -> {args.output}")


if __name__ == "__main__":
    main()
