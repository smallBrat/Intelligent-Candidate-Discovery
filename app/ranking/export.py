from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

from app.ranking.composite import RankedCandidate

SUBMISSION_COLUMNS = ("candidate_id", "rank", "score", "reasoning")


def read_submission_columns(sample_path: Path) -> List[str]:
    with sample_path.open("r", encoding="utf-8", newline="") as fh:
        return next(csv.reader(fh))


def to_submission_row(candidate: RankedCandidate, record: Dict[str, Any] | None = None) -> Dict[str, Any]:
    profile = (record or {}).get("profile") or {}
    title = profile.get("current_title") or profile.get("headline") or "Candidate"
    years = profile.get("years_of_experience")
    parts: List[str] = []
    if years is not None:
        parts.append(f"{title} with {years} yrs")
    else:
        parts.append(str(title))
    core = (
        len(candidate.semantic.search_ranking_evidence)
        if hasattr(candidate.semantic, "search_ranking_evidence")
        else len(candidate.semantic.strengths)
    )
    skill_bits = sum(
        1
        for s in (
            candidate.semantic.embedding_retrieval_score >= 0.35,
            candidate.semantic.search_rank_score >= 0.35,
            candidate.semantic.python_score >= 0.35,
            candidate.semantic.eval_framework_score >= 0.25,
        )
        if s
    )
    if skill_bits:
        parts.append(f"{skill_bits} core technical signals")
    for n in candidate.behavioral.notes:
        if "response" in n.lower():
            parts.append(n)
            break
    if candidate.tier == "borderline":
        parts.append("borderline fit")
    reasoning = "; ".join(parts) + "."
    return {
        "candidate_id": candidate.candidate_id,
        "rank": candidate.rank,
        "score": candidate.final_score,
        "reasoning": reasoning,
    }


def write_submission_csv(
    path: Path,
    candidates: List[RankedCandidate],
    columns: List[str],
    records_by_id: Dict[str, Dict[str, Any]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records_by_id = records_by_id or {}
    rows = [to_submission_row(c, records_by_id.get(c.candidate_id)) for c in candidates]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})
