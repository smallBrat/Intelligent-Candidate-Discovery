from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


@dataclass
class RankingConfig:
    """All thresholds in one configurable object."""

    shortlist_limit: int = 100
    retrieval_pool_size: int = 500
    rerank_pool_size: int = 500

    # Experience band
    min_years_experience: float = 4.0
    max_years_experience_soft: float = 12.0

    # Minimum sub-scores for tier classification
    min_python_score: float = 0.30
    min_search_rank_score: float = 0.30
    min_eval_framework_score: float = 0.20
    min_product_company_signal: float = 0.25
    min_recent_coding_signal: float = 0.30

    # Composite thresholds
    min_semantic_composite: float = 0.32
    min_final_score_for_shortlist: float = 0.30

    # Hard-reject toggles
    hard_reject_research_only: bool = True
    hard_reject_consulting_only: bool = True
    hard_reject_langchain_only: bool = True
    hard_reject_no_recent_code: bool = True
    hard_reject_cv_only_no_nlp: bool = True
    hard_reject_marketing_primary: bool = True

    # Score component weights (must sum to ~1.0)
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "semantic": 0.55,
            "behavioral": 0.20,
            "retrieval": 0.10,
            "rerank": 0.15,
        }
    )
    soft_penalty_cap: float = 0.35
    random_seed: int = 42


def load_ranking_config(path: Path | None = None) -> RankingConfig:
    cfg = RankingConfig()
    if path is None:
        path = Path(__file__).resolve().parents[2] / "config" / "ranking_config.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for key, value in data.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
    total = sum(cfg.weights.values())
    if abs(total - 1.0) > 0.05:
        raise ValueError(f"weights must sum to ~1.0, got {total}")
    return cfg
