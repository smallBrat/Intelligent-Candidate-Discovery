from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from app.services.scoring_config import ScoringConfig
from app.services.scoring_features import RoleAnalysis, SkillFitResult


@dataclass
class EligibilityDecision:
    eligible: bool
    eligibility_status: str  # eligible | borderline | rejected
    eligibility_reasons_passed: List[str] = field(default_factory=list)
    eligibility_reasons_failed: List[str] = field(default_factory=list)
    rejection_reason: str | None = None
    borderline_reason: str | None = None
    final_decision_bucket: str = ""


def evaluate_eligibility(
    *,
    role: RoleAnalysis,
    critical: SkillFitResult,
    must: SkillFitResult,
    experience_fit: float,
    config: ScoringConfig,
) -> EligibilityDecision:
    """Classify tier for shortlist selection. Hard exclusion is applied separately in shortlist.py."""
    passed: List[str] = []
    failed: List[str] = []
    critical_count = len(critical.matched)

    if role.role_alignment_level == "aligned_technical":
        passed.append("aligned technical role family")
    elif role.role_alignment_level == "adjacent_technical":
        passed.append("adjacent technical role with some relevance")
    elif role.role_alignment_level == "misaligned_nontechnical":
        failed.append(f"primary role misaligned: {role.role_family}")
    else:
        failed.append("ambiguous role without clear technical alignment")

    if critical_count >= config.min_critical_skills_for_eligible:
        passed.append(f"{critical_count} critical skills matched (eligible threshold)")
    elif critical_count >= config.min_critical_skills_for_borderline:
        passed.append(f"{critical_count} critical skill matched (borderline threshold)")
    else:
        failed.append("below critical skill threshold")

    if must.score >= config.min_must_have_ratio_for_eligible:
        passed.append(f"must-have coverage {must.score:.0%}")
    elif must.score > 0:
        passed.append(f"partial must-have coverage {must.score:.0%}")
    else:
        failed.append("no must-have skills matched")

    if experience_fit >= config.min_experience_fit_for_eligible:
        passed.append(f"experience fit {experience_fit:.2f}")
    elif experience_fit >= 0.35:
        passed.append(f"experience partially fits ({experience_fit:.2f})")
    else:
        failed.append(f"experience weak for required band ({experience_fit:.2f})")

    if role.transition_detected:
        passed.append("technical transition detected in career/skills")

    # Eligible tier
    if (
        critical_count >= config.min_critical_skills_for_eligible
        and role.role_alignment_level in ("aligned_technical", "adjacent_technical")
        and must.score >= config.min_must_have_ratio_for_eligible
        and experience_fit >= config.min_experience_fit_for_eligible
    ):
        return EligibilityDecision(
            eligible=True,
            eligibility_status="eligible",
            eligibility_reasons_passed=passed,
            eligibility_reasons_failed=failed,
            final_decision_bucket="eligible",
        )

    # Borderline tier
    borderline_reasons: List[str] = []
    if critical_count >= config.min_critical_skills_for_borderline:
        borderline_reasons.append("partial critical skill match")
    if role.role_alignment_level == "adjacent_technical":
        borderline_reasons.append("adjacent technical role")
    if role.role_alignment_level == "aligned_technical" and critical_count < config.min_critical_skills_for_eligible:
        borderline_reasons.append("aligned role but missing some critical skills")
    if role.transition_detected:
        borderline_reasons.append("career transition into technical work")
    if role.role_alignment_level == "ambiguous" and critical_count >= 1:
        borderline_reasons.append("ambiguous role with some technical evidence")

    if borderline_reasons and (
        critical_count >= config.min_critical_skills_for_borderline
        or (role.role_alignment_level == "adjacent_technical" and must.score > 0)
        or role.transition_detected
    ):
        return EligibilityDecision(
            eligible=True,
            eligibility_status="borderline",
            eligibility_reasons_passed=passed,
            eligibility_reasons_failed=failed,
            borderline_reason="; ".join(borderline_reasons),
            final_decision_bucket="borderline",
        )

    # Rejected tier (may still be scored; hard filter may drop later)
    rejection = "Insufficient critical skills, role alignment, or must-have coverage"
    if role.role_alignment_level == "misaligned_nontechnical":
        rejection = "Non-technical primary role without sufficient technical override"

    return EligibilityDecision(
        eligible=False,
        eligibility_status="rejected",
        eligibility_reasons_passed=passed,
        eligibility_reasons_failed=failed,
        rejection_reason=rejection,
        final_decision_bucket="rejected",
    )
