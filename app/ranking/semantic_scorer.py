"""Semantic fit scorer for the Redrob Senior AI Engineer JD.

Scores candidates on evidence of actual production fit, not keyword overlap.
Each sub-score reflects a dimension the JD explicitly prioritises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from app.ranking.candidate_evidence import CandidateEvidence
from app.ranking.config import RankingConfig
from app.ranking.jd_rubric import JDRubric


@dataclass
class SemanticScore:
    score: float
    python_score: float
    search_rank_score: float
    eval_framework_score: float
    embedding_retrieval_score: float
    product_company_score: float
    production_ml_score: float
    strengths: List[str] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, v))


def score_semantic_fit(evidence: CandidateEvidence, jd: JDRubric, config: RankingConfig) -> SemanticScore:
    strengths: List[str] = []
    gaps: List[str] = []

    # --- Python engineering strength ---
    # JD says: "Strong Python. Yes really, we care about code quality."
    python_score = _clip01(1.0 if evidence.python_evidence else 0.15)
    if evidence.python_evidence:
        strengths.append("Python evidenced in skills/career")
    else:
        gaps.append("Python not evidenced")

    # --- Embeddings / retrieval evidence ---
    # JD says: "Production experience with embeddings-based retrieval systems"
    emb_hits = len(evidence.embedding_retrieval_evidence)
    emb_score = _clip01(min(1.0, emb_hits * 0.35))
    if evidence.embedding_retrieval_evidence:
        strengths.append(
            "Embeddings/vector retrieval evidence: " + ", ".join(evidence.embedding_retrieval_evidence[:3])
        )
    else:
        gaps.append("No embeddings/retrieval evidence")

    # --- Search / ranking systems evidence ---
    # JD says: "shipped at least one end-to-end ranking, search, or recommendation system"
    search_hits = len(evidence.search_ranking_evidence)
    prod_hits = len(evidence.production_ml_evidence)
    search_score = _clip01(min(1.0, search_hits * 0.30 + prod_hits * 0.20))
    if evidence.search_ranking_evidence:
        strengths.append("Search/ranking systems evidence")
    else:
        gaps.append("Limited shipped search/ranking evidence")

    # --- Evaluation framework experience ---
    # JD says: "Hands-on experience designing evaluation frameworks for ranking systems"
    eval_hits = len(evidence.eval_framework_evidence)
    eval_score = _clip01(min(1.0, eval_hits * 0.45))
    if evidence.eval_framework_evidence:
        strengths.append("Ranking evaluation metrics experience")
    else:
        gaps.append("Evaluation framework evidence weak")

    # --- Production ML deployment ---
    prod_score = _clip01(
        min(1.0, prod_hits * 0.4 + (0.2 if evidence.recent_coding_signal > 0.6 else 0.0))
    )
    if evidence.production_ml_evidence:
        strengths.append("Production ML deployment language in profile")

    # --- Product-company context ---
    # JD says: "Prefer product-company experience over consulting-only history"
    product_score = _clip01(
        0.2
        + (0.4 if evidence.product_company_evidence else 0.0)
        + (0.3 if "product_tech" in evidence.company_types else 0.0)
        + (0.1 if not evidence.consulting_only else 0.0)
    )
    if evidence.consulting_only:
        gaps.append("Consulting-heavy career pattern")
    elif product_score >= 0.5:
        strengths.append("Product-company or marketplace context")

    # --- Experience band ---
    # JD says: "5-9 years" but "we'll seriously consider candidates outside the band"
    exp_score = 1.0
    if jd.experience_min_years and evidence.years_experience < jd.experience_min_years - 1:
        exp_score = max(0.3, 1.0 - (jd.experience_min_years - evidence.years_experience) / 4)
        gaps.append(f"Below target experience ({evidence.years_experience} yrs)")
    if jd.experience_max_years and evidence.years_experience > config.max_years_experience_soft:
        exp_score *= 0.85

    # --- Composite using JD weighting scheme ---
    w = jd.weighting_scheme
    composite = (
        w.get("embeddings_retrieval", 0.20) * emb_score
        + w.get("production_search_ranking", 0.22) * search_score
        + w.get("python_engineering", 0.15) * python_score
        + w.get("evaluation_frameworks", 0.12) * eval_score
        + w.get("product_company_context", 0.10) * product_score
        + w.get("nice_to_have_ml", 0.10) * prod_score
        + 0.11 * exp_score
    )
    composite = _clip01(composite)

    return SemanticScore(
        score=composite,
        python_score=python_score,
        search_rank_score=search_score,
        eval_framework_score=eval_score,
        embedding_retrieval_score=emb_score,
        product_company_score=product_score,
        production_ml_score=prod_score,
        strengths=strengths,
        gaps=gaps,
    )
