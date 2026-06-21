from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from app.ranking.composite import RankedCandidate, rank_single_candidate, sort_key
from app.ranking.config import RankingConfig, load_ranking_config
from app.ranking.export import SUBMISSION_COLUMNS, write_submission_csv
from app.ranking.jd_rubric import JDRubric, build_jd_rubric, rubric_from_json
from app.ranking.candidate_evidence import parse_candidate_evidence

logger = logging.getLogger(__name__)


@dataclass
class RankingResult:
    selected: List[RankedCandidate]
    all_ranked: List[RankedCandidate]
    stats: Dict[str, Any] = field(default_factory=dict)
    jd: Optional[JDRubric] = None


def select_shortlist(ranked: List[RankedCandidate], config: RankingConfig) -> List[RankedCandidate]:
    """Select top N plausible candidates; never fill with hard rejects or low-tier rejects."""
    pool = [
        c
        for c in ranked
        if not c.hard_reject
        and c.tier in ("eligible", "borderline")
        and c.final_score >= config.min_final_score_for_shortlist
    ]
    pool.sort(key=sort_key)

    eligible = [c for c in pool if c.tier == "eligible"]
    borderline = [c for c in pool if c.tier == "borderline"]
    selected: List[RankedCandidate] = []
    selected.extend(eligible[: config.shortlist_limit])
    if len(selected) < config.shortlist_limit:
        selected.extend(borderline[: config.shortlist_limit - len(selected)])

    for i, c in enumerate(selected, start=1):
        c.rank = i
    return selected


class RankingPipeline:
    def __init__(self, config: RankingConfig | None = None):
        self.config = config or load_ranking_config()

    def parse_jd(self, jd_path: Path | None = None, jd_text: str | None = None) -> JDRubric:
        if jd_text:
            return build_jd_rubric(jd_text)
        path = jd_path or Path("data/processed/job_rubric.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        return rubric_from_json(data)

    def rank_pool(
        self,
        jd: JDRubric,
        candidates_by_id: Mapping[str, Mapping[str, Any]],
        retrieval_scores: Mapping[str, float] | None = None,
        rerank_scores: Mapping[str, float] | None = None,
    ) -> RankingResult:
        retrieval_scores = retrieval_scores or {}
        rerank_scores = rerank_scores or {}
        ranked: List[RankedCandidate] = []

        for cid, record in candidates_by_id.items():
            evidence = parse_candidate_evidence(record)
            rc = rank_single_candidate(
                evidence,
                jd,
                self.config,
                retrieval_score=float(retrieval_scores.get(cid, 0.0)),
                rerank_score=float(rerank_scores.get(cid, 0.0)),
            )
            ranked.append(rc)

        ranked.sort(key=sort_key)
        selected = select_shortlist(ranked, self.config)

        # --- Debugging statistics ---
        hard_filtered = sum(1 for c in ranked if not c.hard_reject)
        must_match = sum(1 for c in ranked if c.semantic.score >= self.config.min_semantic_composite)
        borderline = sum(1 for c in ranked if c.tier == "borderline" and not c.hard_reject)
        eligible = sum(1 for c in ranked if c.tier == "eligible" and not c.hard_reject)
        hard_rejected = sum(1 for c in ranked if c.hard_reject)

        # Score distribution for debugging
        all_scores = [c.final_score for c in ranked]
        top_scores = sorted(all_scores, reverse=True)[:20] if all_scores else []

        stats = {
            "total_candidates_loaded": len(candidates_by_id),
            "hard_rejected": hard_rejected,
            "after_hard_negative_filter": hard_filtered,
            "matching_must_have_semantic": must_match,
            "eligible_band": eligible,
            "borderline_band": borderline,
            "selected_for_shortlist": len(selected),
            "thresholds": {
                "min_semantic_composite": self.config.min_semantic_composite,
                "min_final_score_for_shortlist": self.config.min_final_score_for_shortlist,
                "min_search_rank_score": self.config.min_search_rank_score,
                "min_python_score": self.config.min_python_score,
                "shortlist_limit": self.config.shortlist_limit,
            },
            "score_distribution": {
                "top_5": [round(s, 4) for s in top_scores[:5]],
                "top_20": [round(s, 4) for s in top_scores[:20]],
                "mean": round(sum(all_scores) / len(all_scores), 4) if all_scores else 0,
                "median": round(sorted(all_scores)[len(all_scores) // 2], 4) if all_scores else 0,
            },
        }
        self._log_stats(stats)
        return RankingResult(selected=selected, all_ranked=ranked, stats=stats, jd=jd)

    def export_submission(
        self,
        result: RankingResult,
        output_path: Path,
        sample_submission: Path,
        records_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> Path:
        columns = list(SUBMISSION_COLUMNS)
        if sample_submission.exists():
            import csv

            with sample_submission.open(encoding="utf-8", newline="") as fh:
                columns = next(csv.reader(fh))
        write_submission_csv(output_path, result.selected, columns, dict(records_by_id or {}))
        return output_path

    @staticmethod
    def _log_stats(stats: Dict[str, Any]) -> None:
        logger.info("Ranking stats: %s", json.dumps(stats, indent=2))
        dist = stats.get("score_distribution", {})
        print(
            f"\n=== Ranking summary ===\n"
            f"  loaded:              {stats['total_candidates_loaded']}\n"
            f"  hard rejected:       {stats.get('hard_rejected', 0)}\n"
            f"  after hard filter:   {stats['after_hard_negative_filter']}\n"
            f"  semantic must-match: {stats['matching_must_have_semantic']}\n"
            f"  eligible:            {stats['eligible_band']}\n"
            f"  borderline:          {stats['borderline_band']}\n"
            f"  selected shortlist:  {stats['selected_for_shortlist']}\n"
            f"  --- score distribution ---\n"
            f"  top 5 scores:        {dist.get('top_5', [])}\n"
            f"  mean:                {dist.get('mean', 'n/a')}\n"
            f"  median:              {dist.get('median', 'n/a')}\n"
        )
