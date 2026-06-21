"""Hard-negative detection for the Redrob Senior AI Engineer JD.

Separates HARD REJECT (clear disqualifiers) from SOFT DOWN-RANK
(weak signals, partial fit, missing nice-to-haves).

Hard reject rules are conservative — they fire only when the JD
explicitly says "we will not move forward" AND the candidate's
career evidence confirms the disqualifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from app.ranking.candidate_evidence import NON_TECH_TITLES, CandidateEvidence, ML_TITLES
from app.ranking.config import RankingConfig
from app.ranking.jd_rubric import JDRubric


@dataclass
class HardNegativeResult:
    hard_reject: bool
    reasons: List[str] = field(default_factory=list)


def evaluate_hard_negatives(
    evidence: CandidateEvidence,
    jd: JDRubric,
    config: RankingConfig,
) -> HardNegativeResult:
    reasons: List[str] = []
    title_lower = evidence.current_title.lower()

    # 1. Non-technical primary role without production ML career evidence.
    if config.hard_reject_marketing_primary:
        if any(t in title_lower for t in NON_TECH_TITLES) and not any(t in title_lower for t in ML_TITLES):
            career_evidence = (
                len(evidence.production_ml_evidence) > 0
                and evidence.recent_coding_signal >= 0.5
            )
            if not career_evidence:
                reasons.append("Primary role is non-technical without production ML/search career evidence")

    # 2. Pure research without production deployment.
    if config.hard_reject_research_only and evidence.research_only_signal:
        if len(evidence.production_ml_evidence) == 0:
            reasons.append("Research-only background without production deployment evidence")

    # 3. Consulting-only career without product-company or search systems.
    if config.hard_reject_consulting_only and evidence.consulting_only:
        if not evidence.product_company_evidence and len(evidence.search_ranking_evidence) < 1:
            reasons.append("Consulting-only career without product-company or shipped search systems")

    # 4. LangChain/tutorial/demo-only AI without production ML/search.
    if config.hard_reject_langchain_only and evidence.langchain_only_signal:
        if len(evidence.search_ranking_evidence) == 0 and len(evidence.production_ml_evidence) == 0:
            reasons.append("AI experience appears LangChain/tutorial/demo-only without production ML/search")

    # 5. Non-engineering role with only GenAI/tooling experimentation.
    if config.hard_reject_langchain_only:
        if any(t in title_lower for t in ("project manager", "marketing", "operations", "business analyst")):
            if evidence.langchain_only_signal or (
                len(evidence.llm_finetune_evidence) == 0 and len(evidence.search_ranking_evidence) == 0
            ):
                reasons.append("Non-engineering role with only GenAI/tooling experimentation")

    # 6. CV/speech/robotics without NLP/IR.
    if config.hard_reject_cv_only_no_nlp and evidence.cv_only_no_nlp:
        reasons.append("CV/speech/robotics focus without NLP/IR/retrieval evidence")

    # 7. No recent production coding (with exception for strong search/ranking evidence).
    if config.hard_reject_no_recent_code:
        if evidence.recent_coding_signal < 0.25:
            if len(evidence.search_ranking_evidence) < 2:
                reasons.append("No credible recent hands-on coding / platform activity")

    # 8. Extreme notice period.
    notice_max = jd.notice_period_constraints.get("max_acceptable_notice_days", 90)
    if evidence.notice_period_days is not None and int(evidence.notice_period_days) > notice_max + 60:
        reasons.append(f"Notice period {evidence.notice_period_days}d exceeds practical hiring window")

    # 9. Zero technical depth — no search/ranking/retrieval evidence and non-ML title.
    tech_depth = (
        len(evidence.search_ranking_evidence)
        + len(evidence.embedding_retrieval_evidence)
        + len(evidence.production_ml_evidence)
    )
    if tech_depth == 0 and not any(t in title_lower for t in ML_TITLES):
        reasons.append("No production search/ranking/retrieval evidence in career or skills")

    return HardNegativeResult(hard_reject=len(reasons) > 0, reasons=reasons)
