from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from typing import Any

from app.models.candidate import (
    CandidateCareerEntryNormalized,
    CandidateCareerEntryRaw,
    CandidateEducationNormalized,
    CandidateEducationRaw,
    CandidateProfileNormalized,
    CandidateProfileRaw,
    CandidateQualitySummary,
    CandidateRecordRaw,
    CandidateSignalSnapshot,
    CandidateSignalsRaw,
    CandidateSkillNormalized,
    CandidateSkillRaw,
    CandidateTextBundle,
    NormalizedCandidateRecord,
)
from app.utils.text import clamp, join_nonempty, normalize_whitespace, parse_date, to_bool, to_float, to_int, truncate_text


PROFICIENCY_RANKS = {
    "beginner": 1,
    "intermediate": 2,
    "advanced": 3,
    "expert": 4,
}


def _clean_string(value: Any) -> str | None:
    return normalize_whitespace(value)


def _clean_list_of_strings(values: list[Any] | None) -> list[str]:
    cleaned: list[str] = []
    for value in values or []:
        text = _clean_string(value)
        if text:
            cleaned.append(text)
    return cleaned


def _merge_skill(existing: CandidateSkillNormalized, incoming: CandidateSkillNormalized) -> CandidateSkillNormalized:
    return CandidateSkillNormalized(
        name=existing.name,
        proficiency=incoming.proficiency or existing.proficiency,
        proficiency_rank=max(existing.proficiency_rank, incoming.proficiency_rank),
        endorsements=max(existing.endorsements, incoming.endorsements),
        duration_months=max(existing.duration_months or 0, incoming.duration_months or 0) or None,
    )


def normalize_profile(profile: CandidateProfileRaw | None) -> CandidateProfileNormalized:
    profile = profile or CandidateProfileRaw()
    return CandidateProfileNormalized(
        anonymized_name=_clean_string(profile.anonymized_name),
        headline=_clean_string(profile.headline),
        summary=_clean_string(profile.summary),
        location=_clean_string(profile.location),
        country=_clean_string(profile.country),
        years_of_experience=to_float(profile.years_of_experience),
        current_title=_clean_string(profile.current_title),
        current_company=_clean_string(profile.current_company),
        current_company_size=_clean_string(profile.current_company_size),
        current_industry=_clean_string(profile.current_industry),
    )


def normalize_skills(skills: list[CandidateSkillRaw] | None) -> list[CandidateSkillNormalized]:
    grouped: dict[str, CandidateSkillNormalized] = {}
    for skill in skills or []:
        name = _clean_string(skill.name)
        if not name:
            continue
        normalized = CandidateSkillNormalized(
            name=name,
            proficiency=_clean_string(skill.proficiency),
            proficiency_rank=PROFICIENCY_RANKS.get((_clean_string(skill.proficiency) or "").lower(), 0),
            endorsements=max(0, to_int(skill.endorsements) or 0),
            duration_months=max(0, to_int(skill.duration_months) or 0) if skill.duration_months is not None else None,
        )
        if name in grouped:
            grouped[name] = _merge_skill(grouped[name], normalized)
        else:
            grouped[name] = normalized

    return sorted(
        grouped.values(),
        key=lambda item: (-item.proficiency_rank, -item.endorsements, -(item.duration_months or 0), item.name.lower()),
    )


def normalize_education(education: list[CandidateEducationRaw] | None) -> list[CandidateEducationNormalized]:
    normalized: list[CandidateEducationNormalized] = []
    for entry in education or []:
        institution = _clean_string(entry.institution)
        degree = _clean_string(entry.degree)
        field_of_study = _clean_string(entry.field_of_study)
        if not any([institution, degree, field_of_study]):
            continue
        normalized.append(
            CandidateEducationNormalized(
                institution=institution,
                degree=degree,
                field_of_study=field_of_study,
                start_year=to_int(entry.start_year),
                end_year=to_int(entry.end_year),
                grade=_clean_string(entry.grade),
                tier=_clean_string(entry.tier),
            )
        )
    return normalized


def normalize_career_history(career_history: list[CandidateCareerEntryRaw] | None) -> list[CandidateCareerEntryNormalized]:
    normalized: list[CandidateCareerEntryNormalized] = []
    for entry in career_history or []:
        title = _clean_string(entry.title)
        company = _clean_string(entry.company)
        description = truncate_text(_clean_string(entry.description), max_chars=360)
        if not any([title, company, description]):
            continue
        normalized.append(
            CandidateCareerEntryNormalized(
                company=company,
                title=title,
                start_date=parse_date(entry.start_date),
                end_date=parse_date(entry.end_date),
                duration_months=max(0, to_int(entry.duration_months) or 0) if entry.duration_months is not None else None,
                is_current=bool(to_bool(entry.is_current)) if entry.is_current is not None else False,
                industry=_clean_string(entry.industry),
                company_size=_clean_string(entry.company_size),
                description=description,
            )
        )

    normalized.sort(
        key=lambda item: (
            not item.is_current,
            item.start_date or date.min,
            item.duration_months or 0,
            item.company or "",
        ),
        reverse=True,
    )
    return normalized


def extract_signal_snapshot(signals: CandidateSignalsRaw | None, reference_date: date | None = None) -> CandidateSignalSnapshot:
    signals = signals or CandidateSignalsRaw()
    reference_date = reference_date or date.today()
    signup_date = parse_date(signals.signup_date)
    last_active_date = parse_date(signals.last_active_date)

    salary_range = signals.expected_salary_range_inr_lpa
    if isinstance(salary_range, dict):
        salary_min = to_float(salary_range.get("min"))
        salary_max = to_float(salary_range.get("max"))
    else:
        salary_min = to_float(getattr(salary_range, "min", None))
        salary_max = to_float(getattr(salary_range, "max", None))

    cleaned_assessments: dict[str, float] = {}
    for skill_name, score in (signals.skill_assessment_scores or {}).items():
        key = _clean_string(skill_name)
        raw_score = to_float(score)
        if key and raw_score is not None and 0.0 <= raw_score <= 100.0:
            cleaned_assessments[key] = clamp(raw_score, 0.0, 100.0) or raw_score

    return CandidateSignalSnapshot(
        profile_completeness_score=clamp(to_float(signals.profile_completeness_score), 0.0, 100.0),
        signup_date=signup_date,
        last_active_date=last_active_date,
        days_since_signup=(reference_date - signup_date).days if signup_date else None,
        days_since_last_active=(reference_date - last_active_date).days if last_active_date else None,
        open_to_work_flag=to_bool(signals.open_to_work_flag),
        profile_views_received_30d=to_int(signals.profile_views_received_30d),
        applications_submitted_30d=to_int(signals.applications_submitted_30d),
        recruiter_response_rate=clamp(to_float(signals.recruiter_response_rate), 0.0, 1.0),
        avg_response_time_hours=max(0.0, to_float(signals.avg_response_time_hours) or 0.0) if signals.avg_response_time_hours is not None else None,
        skill_assessment_scores=cleaned_assessments,
        connection_count=max(0, to_int(signals.connection_count) or 0) if signals.connection_count is not None else None,
        endorsements_received=max(0, to_int(signals.endorsements_received) or 0) if signals.endorsements_received is not None else None,
        notice_period_days=max(0, to_int(signals.notice_period_days) or 0) if signals.notice_period_days is not None else None,
        expected_salary_min_inr_lpa=salary_min,
        expected_salary_max_inr_lpa=salary_max,
        preferred_work_mode=_clean_string(signals.preferred_work_mode),
        willing_to_relocate=to_bool(signals.willing_to_relocate),
        github_activity_score=to_float(signals.github_activity_score),
        search_appearance_30d=max(0, to_int(signals.search_appearance_30d) or 0) if signals.search_appearance_30d is not None else None,
        saved_by_recruiters_30d=max(0, to_int(signals.saved_by_recruiters_30d) or 0) if signals.saved_by_recruiters_30d is not None else None,
        interview_completion_rate=clamp(to_float(signals.interview_completion_rate), 0.0, 1.0),
        offer_acceptance_rate=to_float(signals.offer_acceptance_rate),
        verified_email=to_bool(signals.verified_email),
        verified_phone=to_bool(signals.verified_phone),
        linkedin_connected=to_bool(signals.linkedin_connected),
    )


def synthesize_skills_text(skills: list[CandidateSkillNormalized]) -> str | None:
    if not skills:
        return None
    parts = []
    for skill in skills:
        fragments = [skill.name]
        if skill.proficiency:
            fragments.append(skill.proficiency)
        if skill.endorsements:
            fragments.append(f"{skill.endorsements} endorsements")
        if skill.duration_months is not None:
            fragments.append(f"{skill.duration_months} months")
        parts.append(" (" + ", ".join(fragments[1:]) + ")" if len(fragments) > 1 else "")
    rendered = [
        f"{skill.name}{fragment}" if fragment else skill.name
        for skill, fragment in zip(skills, parts, strict=False)
    ]
    return "; ".join(rendered)


def synthesize_career_summary(career_history: list[CandidateCareerEntryNormalized], profile: CandidateProfileNormalized) -> str | None:
    if not career_history and not any([profile.current_title, profile.current_company, profile.current_industry]):
        return None

    current_role = join_nonempty([
        profile.current_title,
        f"at {profile.current_company}" if profile.current_company else None,
        f"in {profile.current_industry}" if profile.current_industry else None,
    ])

    history_bits: list[str] = []
    total_months = 0
    for entry in career_history[:3]:
        total_months += entry.duration_months or 0
        role = join_nonempty([
            entry.title,
            f"at {entry.company}" if entry.company else None,
            f"({entry.duration_months}m)" if entry.duration_months is not None else None,
        ])
        if role:
            history_bits.append(role)

    experience_line = f"About {profile.years_of_experience:.1f} years experience" if profile.years_of_experience is not None else None
    history_line = f"Recent roles: {'; '.join(history_bits)}" if history_bits else None
    summary = join_nonempty([experience_line, current_role, history_line])

    if total_months:
        summary = join_nonempty([summary, f"Tracked career history totals ~{total_months} months"])
    return summary


def synthesize_education_text(education: list[CandidateEducationNormalized]) -> str | None:
    if not education:
        return None
    parts = []
    for entry in education[:3]:
        components = [entry.degree, entry.field_of_study, entry.institution]
        text = join_nonempty([part for part in components if part], separator=" - ")
        if text:
            parts.append(text)
    return "; ".join(parts) or None


def synthesize_candidate_text(
    profile: CandidateProfileNormalized,
    skills: list[CandidateSkillNormalized],
    career_history: list[CandidateCareerEntryNormalized],
    education: list[CandidateEducationNormalized],
    signals: CandidateSignalSnapshot,
) -> CandidateTextBundle:
    skills_text = synthesize_skills_text(skills)
    career_text = synthesize_career_summary(career_history, profile)
    education_text = synthesize_education_text(education)

    core_text = join_nonempty(
        [
            profile.headline,
            profile.summary,
            join_nonempty([profile.current_title, profile.current_company, profile.current_industry, profile.location, profile.country]),
            skills_text,
            career_text,
            education_text,
        ]
    )

    signal_bits = [
        f"open to work: {signals.open_to_work_flag}" if signals.open_to_work_flag is not None else None,
        f"notice period: {signals.notice_period_days} days" if signals.notice_period_days is not None else None,
        f"work mode: {signals.preferred_work_mode}" if signals.preferred_work_mode else None,
        f"github activity: {signals.github_activity_score}" if signals.github_activity_score is not None else None,
    ]

    full_text = join_nonempty([core_text, join_nonempty(signal_bits)]) if core_text else ""

    return CandidateTextBundle(
        full_text=full_text,
        skills_text=skills_text,
        career_text=career_text,
        education_text=education_text,
    )


def collect_quality_warnings(candidate: CandidateRecordRaw, profile: CandidateProfileNormalized, signals: CandidateSignalSnapshot) -> CandidateQualitySummary:
    missing_fields: list[str] = []
    warnings: list[str] = []

    if not candidate.candidate_id:
        missing_fields.append("candidate_id")
    for field_name in ["headline", "summary", "current_title", "current_company", "years_of_experience"]:
        if getattr(profile, field_name) in (None, ""):
            missing_fields.append(f"profile.{field_name}")

    if not candidate.skills:
        missing_fields.append("skills")
    if not candidate.career_history:
        missing_fields.append("career_history")
    if not candidate.redrob_signals:
        missing_fields.append("redrob_signals")

    if signals.profile_completeness_score is not None and signals.profile_completeness_score < 50:
        warnings.append("low_profile_completeness")
    if signals.github_activity_score is not None and signals.github_activity_score < 0:
        warnings.append("missing_github_signal")
    if signals.offer_acceptance_rate is not None and signals.offer_acceptance_rate < 0:
        warnings.append("no_offer_history")
    if signals.recruiter_response_rate is not None and signals.recruiter_response_rate < 0.2:
        warnings.append("low_recruiter_response_rate")
    if signals.days_since_last_active is not None and signals.days_since_last_active > 90:
        warnings.append("inactive_profile")

    structural_missing_fields = {
        "candidate_id",
        "profile.headline",
        "profile.current_title",
        "profile.current_company",
        "profile.years_of_experience",
        "skills",
        "career_history",
        "redrob_signals",
    }

    return CandidateQualitySummary(
        missing_fields=missing_fields,
        warnings=warnings,
        source_record_is_partial=any(field in structural_missing_fields for field in missing_fields),
    )


def normalize_candidate_record(candidate: CandidateRecordRaw | dict[str, Any], reference_date: date | None = None) -> NormalizedCandidateRecord:
    raw = candidate if isinstance(candidate, CandidateRecordRaw) else CandidateRecordRaw.model_validate(candidate)

    profile = normalize_profile(raw.profile)
    skills = normalize_skills(raw.skills)
    career_history = normalize_career_history(raw.career_history)
    education = normalize_education(raw.education)
    signals = extract_signal_snapshot(raw.redrob_signals, reference_date=reference_date)
    quality = collect_quality_warnings(raw, profile, signals)
    text = synthesize_candidate_text(profile, skills, career_history, education, signals)

    candidate_id = raw.candidate_id or "UNKNOWN_CANDIDATE"
    return NormalizedCandidateRecord(
        candidate_id=candidate_id,
        profile=profile,
        skills=skills,
        career_history=career_history,
        education=education,
        signals=signals,
        text=text,
        quality=quality,
    )


def normalize_candidates(candidates: list[CandidateRecordRaw | dict[str, Any]], reference_date: date | None = None) -> list[NormalizedCandidateRecord]:
    return [normalize_candidate_record(candidate, reference_date=reference_date) for candidate in candidates]
