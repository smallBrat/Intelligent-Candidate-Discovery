from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from app.services.scoring_types import ScoredCandidate, ranking_sort_key
from app.services.scoring_config import ScoringConfig

logger = logging.getLogger(__name__)

SUBMISSION_COLUMNS = ("candidate_id", "rank", "score", "reasoning")


def passes_hard_filter(candidate: ScoredCandidate, config: ScoringConfig) -> bool:
    """Exclude clearly bad profiles; keep high-precision pool."""
    comps = candidate.components
    evidence = candidate.evidence
    critical_count = len(evidence.get("critical_skills_matched") or [])
    role_level = evidence.get("role_alignment_level") or ""
    contradiction = float(comps.get("contradiction_penalty", 0.0))
    role_fit = float(comps.get("role_fit", 0.0))
    must_fit = float(comps.get("must_have_skill_fit", 0.0))
    domain_fit = float(comps.get("domain_fit", 0.0))

    if contradiction >= config.contradiction_max:
        return False
    if role_level == "misaligned_nontechnical" and critical_count < config.critical_skill_min:
        if not evidence.get("transition_detected"):
            return False
    if role_fit < config.role_fit_min and critical_count < config.critical_skill_min:
        return False
    if must_fit < config.must_have_min and critical_count < config.critical_skill_min:
        return False
    if domain_fit < config.domain_fit_min and critical_count == 0:
        return False
    if critical_count < config.critical_skill_min and role_level == "misaligned_nontechnical":
        return False
    return True


def build_submission_reasoning(candidate: ScoredCandidate, record: Dict[str, Any]) -> str:
    profile = record.get("profile") or {}
    signals = record.get("signals") or {}
    evidence = candidate.evidence
    title = profile.get("current_title") or profile.get("headline") or "Candidate"
    years = evidence.get("years_of_experience")
    crit_n = len(evidence.get("critical_skills_matched") or [])
    rate = signals.get("recruiter_response_rate")

    parts: List[str] = [str(title)]
    if years is not None:
        parts[0] = f"{title} with {years} yrs"
    if crit_n:
        parts.append(f"{crit_n} critical skills matched")
    elif evidence.get("must_have_skills_matched"):
        parts.append(f"{len(evidence['must_have_skills_matched'])} must-have skills matched")
    if rate is not None:
        parts.append(f"response rate {float(rate):.2f}")
    tier = candidate.eligibility.eligibility_status
    if tier == "borderline":
        parts.append("borderline fit")
    return "; ".join(parts) + "."


def select_shortlist(
    scored: List[ScoredCandidate],
    config: ScoringConfig,
) -> Tuple[List[ScoredCandidate], Dict[str, int]]:
    """
    Filter then select up to shortlist_limit candidates.
    Priority: eligible first, then borderline; never include rejected tier.
    """
    stats = {
        "total_scored": len(scored),
        "passed_hard_filter": 0,
        "eligible": 0,
        "borderline": 0,
        "rejected_tier": 0,
        "selected": 0,
    }

    survivors = [c for c in scored if passes_hard_filter(c, config)]
    stats["passed_hard_filter"] = len(survivors)

    eligible = sorted(
        [c for c in survivors if c.eligibility.eligibility_status == "eligible"],
        key=ranking_sort_key,
    )
    borderline = sorted(
        [c for c in survivors if c.eligibility.eligibility_status == "borderline"],
        key=ranking_sort_key,
    )
    stats["eligible"] = len(eligible)
    stats["borderline"] = len(borderline)
    stats["rejected_tier"] = len(scored) - len(eligible) - len(borderline)

    limit = config.shortlist_limit
    selected: List[ScoredCandidate] = []
    selected.extend(eligible[:limit])
    if len(selected) < limit:
        remaining = limit - len(selected)
        selected.extend(borderline[:remaining])

    for rank, item in enumerate(selected, start=1):
        item.rank = rank

    stats["selected"] = len(selected)
    return selected, stats


def to_submission_rows(
    selected: List[ScoredCandidate],
    candidates_by_id: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in selected:
        record = candidates_by_id.get(item.candidate_id, {})
        rows.append(
            {
                "candidate_id": item.candidate_id,
                "rank": item.rank,
                "score": round(item.final_score, 4),
                "reasoning": build_submission_reasoning(item, record),
            }
        )
    return rows


def log_shortlist_summary(stats: Dict[str, int]) -> None:
    logger.info(
        "Shortlist summary: total_scored=%s passed_hard_filter=%s eligible=%s "
        "borderline=%s rejected_tier=%s selected=%s",
        stats["total_scored"],
        stats["passed_hard_filter"],
        stats["eligible"],
        stats["borderline"],
        stats["rejected_tier"],
        stats["selected"],
    )
    print(
        f"Shortlist: scored={stats['total_scored']} "
        f"after_hard_filter={stats['passed_hard_filter']} "
        f"eligible={stats['eligible']} borderline={stats['borderline']} "
        f"selected={stats['selected']}"
    )
