"""Composite scoring and ranking for the Redrob Senior AI Engineer JD.

Combines semantic fit, behavioral fit, retrieval, and rerank scores into
a final score.  Separates hard rejects from soft down-ranks and classifies
candidates into eligible / borderline / reject tiers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from app.ranking.behavioral_scorer import BehavioralScore, score_behavioral_fit
from app.ranking.candidate_evidence import CandidateEvidence
from app.ranking.config import RankingConfig
from app.ranking.hard_negatives import HardNegativeResult, evaluate_hard_negatives
from app.ranking.jd_rubric import JDRubric
from app.ranking.semantic_scorer import SemanticScore, score_semantic_fit


@dataclass
class RankedCandidate:
    candidate_id: str
    final_score: float
    tier: str  # eligible | borderline | reject
    hard_reject: bool
    semantic: SemanticScore
    behavioral: BehavioralScore
    hard_negative: HardNegativeResult
    retrieval_score: float = 0.0
    rerank_score: float = 0.0
    soft_penalties: List[str] = field(default_factory=list)
    recruiter_summary: str = ""
    explanation: str = ""
    rank: int = 0


def _soft_penalties(
    evidence: CandidateEvidence,
    semantic: SemanticScore,
    behavioral: BehavioralScore,
    config: RankingConfig,
) -> tuple[float, List[str]]:
    """Compute soft down-rank penalties for weak signals.

    These are NOT hard rejects — they reduce the final score but do not
    eliminate the candidate.  This is where "partial fit" and "missing
    nice-to-haves" are handled.
    """
    penalty = 0.0
    notes: List[str] = []

    # Short-tenure pattern (title-chaser signal from JD)
    if evidence.title_chaser_signal > 0.6:
        penalty += 0.08
        notes.append("short-tenure pattern")

    # Consulting-heavy history without product-company evidence
    if evidence.consulting_only:
        penalty += 0.06
        notes.append("consulting-heavy history")

    # Self-learner only — AI/ML at hobby level, not professional production
    if evidence.self_learner_only_signal:
        penalty += 0.12
        notes.append("AI/ML only at self-learner level, not professional production")

    # Weak Python evidence
    if semantic.python_score < config.min_python_score:
        penalty += 0.05
        notes.append("weak Python evidence")

    # Weak search/ranking evidence
    if semantic.search_rank_score < config.min_search_rank_score:
        penalty += 0.06
        notes.append("weak search/ranking evidence")

    # Low availability signal (inactive platform, poor response rate)
    if behavioral.availability_score < 0.4:
        penalty += 0.05
        notes.append("low availability signal")

    # Missing evaluation framework experience (nice-to-have but valued)
    if semantic.eval_framework_score < config.min_eval_framework_score:
        penalty += 0.03
        notes.append("evaluation framework experience weak")

    # No product-company context
    if semantic.product_company_score < config.min_product_company_signal:
        penalty += 0.04
        notes.append("limited product-company context")

    return min(config.soft_penalty_cap, penalty), notes


def _classify_tier(
    hard: HardNegativeResult,
    semantic: SemanticScore,
    behavioral: BehavioralScore,
    config: RankingConfig,
) -> str:
    """Classify candidate into eligible / borderline / reject tier.

    Eligible: strong semantic fit + core technical signals + reasonable behavioral.
    Borderline: partial fit, some gaps, but not disqualified.
    Reject: hard disqualifier OR semantic score too low to be plausible.
    """
    if hard.hard_reject:
        return "reject"

    has_core_tech = (
        semantic.search_rank_score >= config.min_search_rank_score * 0.75
        or semantic.embedding_retrieval_score >= 0.35
    )

    # Eligible: strong semantic composite + core tech + Python
    if (
        semantic.score >= config.min_semantic_composite
        and has_core_tech
        and semantic.python_score >= config.min_python_score * 0.9
    ):
        return "eligible"

    # Borderline: decent semantic score + some core tech evidence
    if semantic.score >= config.min_semantic_composite * 0.85 and has_core_tech:
        return "borderline"

    # Borderline: strong search/ranking evidence even if composite is lower
    if semantic.search_rank_score >= 0.5 and semantic.python_score >= 0.3:
        return "borderline"

    return "reject"


def _build_explanations(
    evidence: CandidateEvidence,
    semantic: SemanticScore,
    behavioral: BehavioralScore,
    hard: HardNegativeResult,
    tier: str,
    final_score: float,
) -> tuple[str, str]:
    """Build recruiter-facing summary and detailed explanation."""
    if hard.hard_reject:
        summary = f"Not recommended: {hard.reasons[0] if hard.reasons else 'hard disqualifier'}."
        detail = summary + " " + "; ".join(hard.reasons[:3])
        return summary, detail

    title = evidence.current_title or "Candidate"
    summary_parts = [f"{tier.title()} fit ({final_score:.2f})"]
    if semantic.strengths:
        summary_parts.append(semantic.strengths[0])
    if semantic.gaps:
        summary_parts.append(f"Gap: {semantic.gaps[0]}")
    summary = f"{title}: " + "; ".join(summary_parts) + "."

    detail_parts = [
        f"{evidence.years_experience:.1f} yrs experience",
        f"semantic={semantic.score:.2f}",
        f"behavioral={behavioral.score:.2f}",
    ]
    if semantic.strengths:
        detail_parts.append("Strengths: " + "; ".join(semantic.strengths[:3]))
    if semantic.gaps:
        detail_parts.append("Gaps: " + "; ".join(semantic.gaps[:2]))
    if behavioral.notes:
        detail_parts.append(behavioral.notes[0])
    return summary, " ".join(detail_parts) + "."


def rank_single_candidate(
    evidence: CandidateEvidence,
    jd: JDRubric,
    config: RankingConfig,
    retrieval_score: float = 0.0,
    rerank_score: float = 0.0,
) -> RankedCandidate:
    """Score a single candidate through the full pipeline."""
    hard = evaluate_hard_negatives(evidence, jd, config)
    semantic = score_semantic_fit(evidence, jd, config)
    behavioral = score_behavioral_fit(evidence, jd, config)
    soft_pen, soft_notes = _soft_penalties(evidence, semantic, behavioral, config)

    w = config.weights
    # Calibrate retrieval/rerank to 0-1 if raw provided
    ret_cal = max(0.0, min(1.0, retrieval_score))
    rer_cal = max(0.0, min(1.0, (rerank_score + 8) / 8)) if rerank_score < 0 else max(0.0, min(1.0, rerank_score))

    base = (
        w["semantic"] * semantic.score
        + w["behavioral"] * behavioral.score
        + w["retrieval"] * ret_cal
        + w["rerank"] * rer_cal
    )
    final = max(0.0, base - soft_pen)
    if hard.hard_reject:
        final = min(final, 0.05)

    tier = _classify_tier(hard, semantic, behavioral, config)
    if evidence.self_learner_only_signal and tier == "borderline":
        tier = "reject"
    summary, explanation = _build_explanations(evidence, semantic, behavioral, hard, tier, final)

    return RankedCandidate(
        candidate_id=evidence.candidate_id,
        final_score=round(final, 4),
        tier=tier,
        hard_reject=hard.hard_reject,
        semantic=semantic,
        behavioral=behavioral,
        hard_negative=hard,
        retrieval_score=ret_cal,
        rerank_score=rer_cal,
        soft_penalties=soft_notes,
        recruiter_summary=summary,
        explanation=explanation,
    )


def sort_key(c: RankedCandidate) -> tuple:
    """Sort key: eligible first, then by descending score, then by evidence depth."""
    tier_order = {"eligible": 0, "borderline": 1, "reject": 2}
    return (
        tier_order.get(c.tier, 3),
        -c.final_score,
        -c.rerank_score,
        -c.retrieval_score,
        -c.semantic.search_rank_score,
        -c.semantic.embedding_retrieval_score,
        c.candidate_id,
    )
