from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from app.services.scoring_eligibility import EligibilityDecision


@dataclass
class ScoredCandidate:
    candidate_id: str
    rank: int
    final_score: float
    components: Dict[str, float]
    evidence: Dict[str, Any]
    explanation: str
    recruiter_summary: str
    eligibility: EligibilityDecision
    preview: str | None = None
    retrieval_rank: int | None = None
    rerank_rank: int | None = None

    def to_dict(self) -> Dict[str, Any]:
        elig = self.eligibility
        ev = self.evidence
        return {
            "candidate_id": self.candidate_id,
            "rank": self.rank,
            "final_score": round(self.final_score, 4),
            "eligible": elig.eligible,
            "eligibility_status": elig.eligibility_status,
            "final_decision_bucket": elig.final_decision_bucket,
            "rejection_reason": elig.rejection_reason,
            "borderline_reason": elig.borderline_reason,
            "eligibility_reasons_passed": elig.eligibility_reasons_passed,
            "eligibility_reasons_failed": elig.eligibility_reasons_failed,
            "components": {k: round(v, 4) for k, v in self.components.items()},
            "evidence": self.evidence,
            "explanation": self.explanation,
            "recruiter_summary": self.recruiter_summary,
            "key_evidence_snippets": ev.get("key_evidence_snippets", []),
            "risk_flags": ev.get("risk_flags", []),
            # Top-level recruiter-facing fields
            "years_of_experience": ev.get("years_of_experience"),
            "role_family": ev.get("role_family"),
            "role_alignment_level": ev.get("role_alignment_level"),
            "current_title": ev.get("current_title"),
            "current_company": ev.get("current_company"),
            "location": ev.get("location"),
            "willing_to_relocate": ev.get("willing_to_relocate"),
            "notice_period_days": ev.get("notice_period_days"),
            "recruiter_response_rate": ev.get("recruiter_response_rate"),
            "preview": self.preview,
            "retrieval_rank": self.retrieval_rank,
            "rerank_rank": self.rerank_rank,
        }


def ranking_sort_key(candidate: ScoredCandidate) -> tuple:
    comps = candidate.components
    return (
        -candidate.final_score,
        -float(comps.get("rerank_score", 0.0)),
        -float(comps.get("retrieval_score", 0.0)),
        -float(comps.get("must_have_skill_fit", 0.0)),
        -float(comps.get("critical_skill_fit", 0.0)),
        candidate.candidate_id,
    )
