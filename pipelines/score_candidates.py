"""Phase 6: combine retrieval, rerank, and structured fit into a final shortlist."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from app.services.scoring import score_candidates
from app.services.scoring_config import ScoringConfig, load_scoring_config
from app.services.shortlist import log_shortlist_summary, select_shortlist
from pipelines.build_candidate_index import iter_normalized_candidates
from pipelines.rerank_candidates import load_retrieval_results, rerank_candidates

logger = logging.getLogger(__name__)

SAMPLE_FILE_NAMES = ("sample", "debug", "tiny", "mini", "head", "subset")
MIN_EXPECTED_CANDIDATES = 1000


def _count_jsonl_rows(path: Path) -> tuple[int, int]:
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
    name = path.name.lower()
    for marker in SAMPLE_FILE_NAMES:
        if marker in name:
            logger.warning("USING SAMPLE/DEBUG FILE: %s", path)
            print(f"\n*** WARNING: Using sample file {path} — results will be limited! ***\n")
            return


def load_candidates_by_id(path: Path, candidate_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    wanted = set(candidate_ids)
    out: Dict[str, Dict[str, Any]] = {}
    for record in iter_normalized_candidates(path):
        cid = record.get("candidate_id")
        if cid in wanted:
            out[cid] = record
            if len(out) == len(wanted):
                break
    missing = wanted - out.keys()
    if missing:
        raise ValueError(f"Missing normalized records for: {sorted(missing)}")
    return out


def write_shortlist_json(path: Path, job_title: str, results: List[Dict[str, Any]], meta: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"job_title": job_title, "scoring_policy": meta, "candidates": results}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _score_label(score: float) -> str:
    """Convert numeric score to human-readable label."""
    if score >= 0.80:
        return "Strong"
    elif score >= 0.70:
        return "Good"
    elif score >= 0.60:
        return "Moderate"
    else:
        return "Weak"


def write_shortlist_csv(path: Path, results: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank",
        "candidate_id",
        "recruiter_readable_score",
        "final_score",
        "eligibility_status",
        "years_of_experience",
        "role_family",
        "current_title",
        "current_company",
        "location",
        "willing_to_relocate",
        "notice_period_days",
        "recruiter_response_rate",
        "key_strengths",
        "key_gaps",
        "risk_flags",
        "recruiter_summary",
        "explanation",
        "key_evidence_snippets",
        "critical_skill_fit",
        "must_have_skill_fit",
        "role_alignment_level",
        "domain_fit",
        "retrieval_rank",
        "rerank_rank",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            comps = row.get("components") or {}
            evidence = row.get("evidence") or {}
            # Build key strengths (top matched skills)
            matched = evidence.get("must_have_skills_matched") or []
            key_strengths = ", ".join(matched[:5]) if matched else ""
            # Build key gaps (top missing skills)
            missing = evidence.get("must_have_skills_missing") or []
            key_gaps = ", ".join(missing[:4]) if missing else ""
            # Format risk flags
            risk_flags = ", ".join(row.get("risk_flags") or [])
            # Format evidence snippets
            snippets = "; ".join(row.get("key_evidence_snippets") or [])
            # Readable score
            readable = f"{_score_label(row.get('final_score', 0))} ({row.get('final_score', 0):.2f})"
            # Response rate formatting
            resp_rate = row.get("recruiter_response_rate")
            if resp_rate is not None:
                resp_rate = f"{float(resp_rate):.0%}"
            # Relocation
            relocate = row.get("willing_to_relocate")
            if relocate is not None:
                relocate = "Yes" if relocate else "No"

            writer.writerow(
                {
                    "rank": row.get("rank"),
                    "candidate_id": row.get("candidate_id"),
                    "recruiter_readable_score": readable,
                    "final_score": row.get("final_score"),
                    "eligibility_status": row.get("eligibility_status"),
                    "years_of_experience": row.get("years_of_experience"),
                    "role_family": evidence.get("role_family"),
                    "current_title": row.get("current_title"),
                    "current_company": row.get("current_company"),
                    "location": row.get("location"),
                    "willing_to_relocate": relocate,
                    "notice_period_days": row.get("notice_period_days"),
                    "recruiter_response_rate": resp_rate,
                    "key_strengths": key_strengths,
                    "key_gaps": key_gaps,
                    "risk_flags": risk_flags,
                    "recruiter_summary": row.get("recruiter_summary"),
                    "explanation": row.get("explanation"),
                    "key_evidence_snippets": snippets,
                    "critical_skill_fit": comps.get("critical_skill_fit"),
                    "must_have_skill_fit": comps.get("must_have_skill_fit"),
                    "role_alignment_level": evidence.get("role_alignment_level"),
                    "domain_fit": comps.get("domain_fit"),
                    "retrieval_rank": row.get("retrieval_rank"),
                    "rerank_rank": row.get("rerank_rank"),
                }
            )


def build_shortlist(
    parsed_job_path: Path,
    candidates_path: Path,
    reranked_rows: List[Dict[str, Any]],
    config: ScoringConfig | None = None,
) -> List[Dict[str, Any]]:
    parsed = json.loads(parsed_job_path.read_text(encoding="utf-8"))
    ids = [r["candidate_id"] for r in reranked_rows]
    by_id = load_candidates_by_id(candidates_path, ids)
    cfg = config or load_scoring_config()
    all_scored = score_candidates(parsed, reranked_rows, by_id, config=cfg)
    if cfg.include_rejected_in_output:
        return [s.to_dict() for s in all_scored]
    selected, _ = select_shortlist(all_scored, cfg)
    return [s.to_dict() for s in selected]


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Final weighted scoring for reranked candidates")
    parser.add_argument("--parsed-job", required=True, help="Parsed job rubric JSON")
    parser.add_argument(
        "--reranked-results",
        default=None,
        help="Phase 5 reranked JSON list; if omitted, runs retrieve+rerank internally",
    )
    parser.add_argument(
        "--candidates",
        default="data/processed/candidates.normalized.jsonl",
        help="Normalized candidates JSONL",
    )
    parser.add_argument("--output-json", default="data/output/shortlist.json", help="Final shortlist JSON path")
    parser.add_argument("--output-csv", default="data/output/shortlist.csv", help="Optional CSV export path")
    parser.add_argument("--weights-json", default=None, help="Optional JSON file overriding default weights")
    parser.add_argument("--include-rejected", action="store_true", help="Include rejected candidates in output")
    parser.add_argument("--top-k", type=int, default=500, help="Top-K when running internal rerank")
    parser.add_argument("--index", default="data/index/candidates.index.faiss")
    parser.add_argument("--metadata", default="data/index/candidates.metadata.json")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    parsed_job_path = Path(args.parsed_job)
    candidates_path = Path(args.candidates)

    # --- Guardrails ---
    _warn_if_sample_file(candidates_path)
    _warn_if_sample_file(parsed_job_path)

    # --- Count source file ---
    total_rows, parse_errors = _count_jsonl_rows(candidates_path)
    logger.info("Source file: %s valid rows, %s errors", total_rows, parse_errors)
    print(f"\n=== Input validation ===")
    print(f"  Candidate file: {candidates_path}")
    print(f"  Valid rows: {total_rows}")
    if total_rows < MIN_EXPECTED_CANDIDATES:
        print(f"  *** WARNING: Only {total_rows} candidates (expected >= {MIN_EXPECTED_CANDIDATES}) ***")

    config = load_scoring_config()
    config.include_rejected_in_output = args.include_rejected
    if args.weights_json:
        custom = json.loads(Path(args.weights_json).read_text(encoding="utf-8"))
        if "weights" in custom:
            config.weights = custom["weights"]
        for key, value in custom.items():
            if hasattr(config, key) and key != "weights":
                setattr(config, key, value)
        config.validate()

    if args.reranked_results:
        reranked_rows = load_retrieval_results(Path(args.reranked_results))
        print(f"  Loaded {len(reranked_rows)} pre-computed reranked candidates")
    else:
        from pipelines.retrieve_candidates import retrieve

        retrieval_results = retrieve(
            Path(args.index),
            Path(args.metadata),
            parsed_job_path,
            args.top_k,
            model_name=args.embedding_model,
        )
        print(f"  Retrieved {len(retrieval_results)} candidates from FAISS index")
        reranked_rows = rerank_candidates(
            parsed_job_path,
            candidates_path,
            retrieval_results,
            rerank_model=args.rerank_model,
        )
        print(f"  Reranked {len(reranked_rows)} candidates")

    parsed = json.loads(parsed_job_path.read_text(encoding="utf-8"))
    ids = [r["candidate_id"] for r in reranked_rows]
    by_id = load_candidates_by_id(candidates_path, ids)
    print(f"  Loaded {len(by_id)} candidate records for scoring")
    all_scored = score_candidates(parsed, reranked_rows, by_id, config=config)
    print(f"  Scored {len(all_scored)} candidates")
    if config.include_rejected_in_output:
        results = [s.to_dict() for s in all_scored]
        stats = {"total_scored": len(all_scored), "selected": len(results)}
    else:
        selected, stats = select_shortlist(all_scored, config)
        log_shortlist_summary(stats)
        results = [s.to_dict() for s in selected]

    job_title = (parsed.get("rubric") or {}).get("job_title") or "Unknown role"
    meta = {
        "gating": "Stage A eligibility then Stage B weighted scoring",
        "weights": config.weights,
        "borderline_score_cap": config.borderline_score_cap,
        "include_rejected_in_output": config.include_rejected_in_output,
        "rerank_calibration": {
            "strong_threshold": config.rerank_strong_threshold,
            "weak_threshold": config.rerank_weak_threshold,
            "reject_below": config.rerank_reject_below,
        },
    }
    write_shortlist_json(Path(args.output_json), job_title, results, meta)
    write_shortlist_csv(Path(args.output_csv), results)

    print(f"\n=== Pipeline summary ===")
    print(f"  Source rows:        {total_rows}")
    print(f"  Retrieved:          {len(reranked_rows)}")
    print(f"  Scored:             {len(all_scored)}")
    print(f"  Selected:           {stats.get('selected', len(results))}")
    print(f"  Output JSON:        {args.output_json}")
    print()

    print(
        json.dumps(
            {
                "job_title": job_title,
                "shortlist_count": len(results),
                "output_json": args.output_json,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
