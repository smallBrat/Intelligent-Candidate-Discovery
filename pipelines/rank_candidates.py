"""Full ranking pipeline: load -> parse JD -> retrieve/rerank pool -> score -> export submission CSV."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

from app.ranking.config import load_ranking_config
from app.ranking.pipeline import RankingPipeline
from pipelines.build_candidate_index import iter_normalized_candidates
from pipelines.rerank_candidates import rerank_candidates
from pipelines.retrieve_candidates import retrieve

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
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


def load_candidates(path: Path, ids: list[str] | None = None) -> Dict[str, dict]:
    wanted = set(ids) if ids else None
    out: Dict[str, dict] = {}
    for record in iter_normalized_candidates(path):
        cid = record.get("candidate_id")
        if not cid:
            continue
        if wanted is None or cid in wanted:
            out[cid] = record
            if wanted and len(out) == len(wanted):
                break
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank candidates for Redrob Senior AI Engineer JD")
    parser.add_argument("--jd", default="data/processed/job_rubric.json")
    parser.add_argument("--candidates", default="data/processed/candidates.normalized.jsonl")
    parser.add_argument("--index", default="data/index/candidates.index.faiss")
    parser.add_argument("--metadata", default="data/index/candidates.metadata.json")
    parser.add_argument("--config", default="config/ranking_config.json")
    parser.add_argument("--sample-submission", default="sample_submission.csv")
    parser.add_argument("--output", default="data/output/submission.csv")
    parser.add_argument("--debug-json", default="data/output/ranking_debug.json")
    parser.add_argument("--reranked-results", default=None)
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    args = parser.parse_args()

    # --- Guardrails ---
    candidates_path = Path(args.candidates)
    _warn_if_sample_file(candidates_path)
    _warn_if_sample_file(Path(args.jd))

    # --- Count source file ---
    total_rows, parse_errors = _count_jsonl_rows(candidates_path)
    logger.info("Source file: %s valid rows, %s errors", total_rows, parse_errors)
    print(f"\n=== Input validation ===")
    print(f"  Candidate file: {candidates_path}")
    print(f"  Valid rows: {total_rows}")
    if total_rows < MIN_EXPECTED_CANDIDATES:
        print(f"  *** WARNING: Only {total_rows} candidates (expected >= {MIN_EXPECTED_CANDIDATES}) ***")

    config = load_ranking_config(Path(args.config))
    pipeline = RankingPipeline(config)
    jd = pipeline.parse_jd(Path(args.jd))
    parsed_job_path = Path(args.jd)

    if args.reranked_results:
        reranked = json.loads(Path(args.reranked_results).read_text(encoding="utf-8"))
        print(f"  Loaded {len(reranked)} pre-computed reranked candidates")
    else:
        pool = min(config.retrieval_pool_size, config.rerank_pool_size)
        logger.info("Retrieving top %s...", pool)
        print(f"  Retrieving top {pool} candidates from FAISS index...")
        retrieval = retrieve(Path(args.index), Path(args.metadata), parsed_job_path, pool, args.embedding_model)
        print(f"  Retrieved {len(retrieval)} candidates")
        logger.info("Reranking %s...", len(retrieval))
        reranked = rerank_candidates(parsed_job_path, candidates_path, retrieval, args.rerank_model)
        print(f"  Reranked {len(reranked)} candidates")

    retrieval_map = {r["candidate_id"]: float(r.get("retrieval_score", 0)) for r in reranked}
    rerank_map = {r["candidate_id"]: float(r.get("rerank_score", 0)) for r in reranked}
    ids = list(retrieval_map.keys())
    by_id = load_candidates(candidates_path, ids)
    print(f"  Loaded {len(by_id)} candidate records for scoring")

    result = pipeline.rank_pool(jd, by_id, retrieval_map, rerank_map)
    pipeline.export_submission(result, Path(args.output), Path(args.sample_submission), by_id)

    debug = {
        "job_title": jd.job_title,
        "stats": result.stats,
        "top_20": [
            {
                "candidate_id": c.candidate_id,
                "rank": c.rank,
                "final_score": c.final_score,
                "tier": c.tier,
                "hard_reject": c.hard_reject,
                "semantic_score": c.semantic.score,
                "recruiter_summary": c.recruiter_summary,
            }
            for c in sorted(result.all_ranked, key=lambda x: -x.final_score)[:20]
        ],
        "selected": [
            {"candidate_id": c.candidate_id, "rank": c.rank, "score": c.final_score, "reasoning": c.recruiter_summary}
            for c in result.selected
        ],
    }
    Path(args.debug_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.debug_json).write_text(json.dumps(debug, indent=2), encoding="utf-8")
    print(json.dumps({"submission": args.output, "rows": len(result.selected)}, indent=2))


if __name__ == "__main__":
    main()
