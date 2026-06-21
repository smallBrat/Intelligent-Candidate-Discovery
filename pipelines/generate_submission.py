"""End-to-end: retrieve -> rerank -> score -> top-100 submission CSV."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from app.services.scoring import score_candidates
from app.services.scoring_config import ScoringConfig, load_scoring_config
from app.services.shortlist import SUBMISSION_COLUMNS, log_shortlist_summary, to_submission_rows
from pipelines.build_candidate_index import iter_normalized_candidates
from pipelines.rerank_candidates import rerank_candidates
from pipelines.retrieve_candidates import retrieve

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_all_candidates_by_id(path: Path, ids: List[str] | None = None) -> Dict[str, Dict[str, Any]]:
    wanted = set(ids) if ids else None
    out: Dict[str, Dict[str, Any]] = {}
    for record in iter_normalized_candidates(path):
        cid = record.get("candidate_id")
        if not cid:
            continue
        if wanted is None or cid in wanted:
            out[cid] = record
            if wanted is not None and len(out) == len(wanted):
                break
    return out


def read_submission_columns(sample_path: Path) -> List[str]:
    with sample_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
    return header


def write_submission_csv(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in columns})


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate hackathon submission CSV (top 100)")
    parser.add_argument("--parsed-job", default="data/processed/job_rubric.json")
    parser.add_argument("--candidates", default="data/processed/candidates.normalized.jsonl")
    parser.add_argument("--index", default="data/index/candidates.index.faiss")
    parser.add_argument("--metadata", default="data/index/candidates.metadata.json")
    parser.add_argument("--sample-submission", default="sample_submission.csv")
    parser.add_argument("--output", default="data/output/submission.csv")
    parser.add_argument("--output-json", default="data/output/shortlist.json")
    parser.add_argument("--config", default="config/shortlist_thresholds.json")
    parser.add_argument("--reranked-results", default=None, help="Skip retrieve/rerank if provided")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    return parser


SAMPLE_FILE_NAMES = (
    "sample",
    "debug",
    "tiny",
    "mini",
    "head",
    "subset",
)

MIN_EXPECTED_CANDIDATES = 1000  # Fail-fast if fewer than this are loaded


def _count_jsonl_rows(path: Path) -> tuple[int, int]:
    """Count valid and invalid rows in a JSONL file."""
    valid = 0
    invalid = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                json.loads(line)
                valid += 1
            except Exception:
                invalid += 1
    return valid, invalid


def _warn_if_sample_file(path: Path) -> None:
    """Warn loudly if the file path looks like a sample/debug file."""
    name = path.name.lower()
    for marker in SAMPLE_FILE_NAMES:
        if marker in name:
            logger.warning(
                "USING SAMPLE/DEBUG FILE: %s — this file likely contains only a small "
                "subset of candidates. For production ranking, use the full dataset: "
                "data/processed/candidates.normalized.jsonl",
                path,
            )
            print(f"\n*** WARNING: Using sample file {path} — results will be limited! ***\n")
            return


def main() -> None:
    args = build_argument_parser().parse_args()
    config = load_scoring_config(Path(args.config) if args.config else None)

    parsed_job_path = Path(args.parsed_job)
    candidates_path = Path(args.candidates)

    # --- Guardrails ---
    _warn_if_sample_file(candidates_path)
    _warn_if_sample_file(parsed_job_path)

    # --- Count source file ---
    logger.info("Counting rows in candidate file: %s", candidates_path)
    total_rows, parse_errors = _count_jsonl_rows(candidates_path)
    logger.info("Source file: %s valid rows, %s parse errors", total_rows, parse_errors)
    print(f"\n=== Input validation ===")
    print(f"  Candidate file: {candidates_path}")
    print(f"  Valid rows: {total_rows}")
    print(f"  Parse errors: {parse_errors}")

    if total_rows < MIN_EXPECTED_CANDIDATES:
        logger.warning(
            "Only %s candidates loaded — expected at least %s. "
            "The pipeline may be using a sample file instead of the full dataset.",
            total_rows,
            MIN_EXPECTED_CANDIDATES,
        )
        print(f"\n*** WARNING: Only {total_rows} candidates loaded (expected >= {MIN_EXPECTED_CANDIDATES}) ***\n")

    parsed = json.loads(parsed_job_path.read_text(encoding="utf-8"))

    # --- Retrieval / Reranking ---
    if args.reranked_results:
        reranked_rows = json.loads(Path(args.reranked_results).read_text(encoding="utf-8"))
        logger.info("Loaded %s reranked candidates from file", len(reranked_rows))
        print(f"  Loaded {len(reranked_rows)} pre-computed reranked candidates")
    else:
        pool = min(config.retrieval_pool_size, config.rerank_pool_size)
        logger.info("Retrieving top %s candidates from FAISS index...", pool)
        print(f"  Retrieving top {pool} candidates from FAISS index...")
        retrieval_results = retrieve(
            Path(args.index),
            Path(args.metadata),
            parsed_job_path,
            pool,
            model_name=args.embedding_model,
        )
        logger.info("Retrieved %s candidates", len(retrieval_results))
        print(f"  Retrieved {len(retrieval_results)} candidates")

        logger.info("Reranking %s candidates...", len(retrieval_results))
        reranked_rows = rerank_candidates(
            parsed_job_path,
            candidates_path,
            retrieval_results,
            rerank_model=args.rerank_model,
        )
        logger.info("Reranked %s candidates", len(reranked_rows))
        print(f"  Reranked {len(reranked_rows)} candidates")

    # --- Load candidate records for scoring ---
    ids = [r["candidate_id"] for r in reranked_rows]
    by_id = load_all_candidates_by_id(candidates_path, ids)
    logger.info("Loaded %s candidate records for scoring", len(by_id))
    print(f"  Loaded {len(by_id)} candidate records for scoring")

    # --- Score ---
    all_scored = score_candidates(parsed, reranked_rows, by_id, config=config)
    logger.info("Scored %s candidates", len(all_scored))

    # --- Select shortlist ---
    from app.services.shortlist import select_shortlist

    selected, stats = select_shortlist(all_scored, config)
    log_shortlist_summary(stats)

    # --- Final guardrail: warn if shortlist is suspiciously small ---
    if len(selected) < 10 and total_rows >= MIN_EXPECTED_CANDIDATES:
        logger.warning(
            "Only %s candidates selected from %s scored — thresholds may be too strict",
            len(selected),
            len(all_scored),
        )
        print(f"\n*** WARNING: Only {len(selected)} candidates selected — check thresholds ***\n")

    # --- Write outputs ---
    submission_cols = read_submission_columns(Path(args.sample_submission))
    submission_rows = to_submission_rows(selected, by_id)
    write_submission_csv(Path(args.output), submission_rows, submission_cols)

    job_title = (parsed.get("rubric") or {}).get("job_title") or "Unknown"
    debug_payload = {
        "job_title": job_title,
        "scoring_policy": {"shortlist_limit": config.shortlist_limit, "thresholds_file": args.config},
        "stats": stats,
        "candidates": [s.to_dict() for s in selected],
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(debug_payload, indent=2), encoding="utf-8")

    # --- Final summary ---
    print(f"\n=== Pipeline summary ===")
    print(f"  Source rows:           {total_rows}")
    print(f"  Retrieved:             {len(reranked_rows)}")
    print(f"  Scored:                {len(all_scored)}")
    print(f"  Passed hard filter:    {stats['passed_hard_filter']}")
    print(f"  Eligible:              {stats['eligible']}")
    print(f"  Borderline:            {stats['borderline']}")
    print(f"  Selected shortlist:    {stats['selected']}")
    print(f"  Output CSV:            {args.output}")
    print(f"  Output JSON:           {args.output_json}")
    print()

    print(json.dumps({"submission": args.output, "rows": len(submission_rows), "stats": stats}, indent=2))


if __name__ == "__main__":
    main()
