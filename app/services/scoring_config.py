from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, List

# Weights apply only to eligible/borderline candidates after gating.
DEFAULT_ELIGIBLE_WEIGHTS: Dict[str, float] = {
    "critical_skill_fit": 0.26,
    "must_have_skill_fit": 0.13,
    "preferred_skill_fit": 0.05,
    "role_fit": 0.18,
    "experience_fit": 0.11,
    "domain_fit": 0.09,
    "rerank_score": 0.08,
    "retrieval_score": 0.05,
    "profile_confidence": 0.05,
}

# Default critical must-haves when not overridden in rubric metadata.
DEFAULT_CRITICAL_SKILL_NAMES: FrozenSet[str] = frozenset(
    {
        "python",
        "embeddings",
        "retrieval",
        "ranking",
        "vector databases",
        "faiss",
        "evaluation frameworks",
        "ndcg",
        "mrr",
        "map",
    }
)


@dataclass
class ScoringConfig:
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_ELIGIBLE_WEIGHTS))

    # Eligibility thresholds
    min_critical_skills_for_eligible: int = 2
    min_critical_skills_for_borderline: int = 1
    min_must_have_ratio_for_eligible: float = 0.35
    min_experience_fit_for_eligible: float = 0.5

    # Borderline / rejection policy
    borderline_score_cap: float = 0.45
    include_rejected_in_output: bool = False

    # Rerank calibration (observed sample: strong ~ -0.12, weak cluster ~ -5.7 to -7.3)
    rerank_strong_threshold: float = -2.0
    rerank_weak_threshold: float = -4.5
    rerank_reject_below: float = -5.5

    # Retrieval absolute calibration (cosine IP on normalized vectors)
    retrieval_floor: float = 0.50
    retrieval_ceiling: float = 0.70

    # Contradiction penalties (subtracted from final score)
    penalty_zero_critical_high_semantic: float = 0.25
    penalty_role_mismatch_high_rerank: float = 0.20
    penalty_generic_domain_no_skills: float = 0.15
    penalty_high_confidence_low_fit: float = 0.10

    # Profile confidence only among eligible; zero for rejected
    profile_confidence_cap_borderline: float = 0.35

    # Domain
    max_weak_domain_contribution: float = 0.25

    # Critical skills override (normalized lowercase)
    critical_skill_names: FrozenSet[str] = DEFAULT_CRITICAL_SKILL_NAMES

    availability_inactive_days: int = 180
    low_response_rate_threshold: float = 0.15

    # Shortlist / hard-filter thresholds (tunable)
    shortlist_limit: int = 100
    retrieval_pool_size: int = 500
    rerank_pool_size: int = 500
    critical_skill_min: int = 1
    must_have_min: float = 0.1
    role_fit_min: float = 0.2
    domain_fit_min: float = 0.0
    contradiction_max: float = 0.35

    def validate(self) -> None:
        total = sum(self.weights.values())
        if abs(total - 1.0) > 0.02:
            raise ValueError(f"weights must sum to ~1.0, got {total:.4f}")


def load_scoring_config(path: Path | None = None) -> ScoringConfig:
    """Load config from JSON threshold file and merge into ScoringConfig."""
    cfg = ScoringConfig()
    if path is None:
        default_path = Path(__file__).resolve().parents[2] / "config" / "shortlist_thresholds.json"
        path = default_path if default_path.exists() else None
    if path and path.exists():
        overrides = json.loads(path.read_text(encoding="utf-8"))
        for key, value in overrides.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
    cfg.validate()
    return cfg
