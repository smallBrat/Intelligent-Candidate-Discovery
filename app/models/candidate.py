from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CandidateSkill(BaseModel):
    name: str = ""
    proficiency: str = ""
    endorsements: int = 0
    duration_months: int | None = None

    model_config = ConfigDict(extra="ignore")

    @field_validator("name", "proficiency", mode="before")
    @classmethod
    def strip_text(cls, value: Any) -> str:
        return str(value).strip() if value is not None else ""


class CandidateEducation(BaseModel):
    institution: str = ""
    degree: str = ""
    field_of_study: str = ""
    start_year: int | None = None
    end_year: int | None = None
    grade: str | None = None
    tier: str = "unknown"

    model_config = ConfigDict(extra="ignore")

    @field_validator("institution", "degree", "field_of_study", "tier", mode="before")
    @classmethod
    def strip_text(cls, value: Any) -> str:
        return str(value).strip() if value is not None else ""


class CandidateCareerHistory(BaseModel):
    company: str = ""
    title: str = ""
    start_date: date | None = None
    end_date: date | None = None
    duration_months: int = 0
    is_current: bool = False
    industry: str = ""
    company_size: str = ""
    description: str = ""

    model_config = ConfigDict(extra="ignore")

    @field_validator("company", "title", "industry", "company_size", "description", mode="before")
    @classmethod
    def strip_text(cls, value: Any) -> str:
        return str(value).strip() if value is not None else ""


class CandidateProfile(BaseModel):
    anonymized_name: str = ""
    headline: str = ""
    summary: str = ""
    location: str = ""
    country: str = ""
    years_of_experience: float = 0.0
    current_title: str = ""
    current_company: str = ""
    current_company_size: str = ""
    current_industry: str = ""

    model_config = ConfigDict(extra="ignore")

    @field_validator(
        "anonymized_name",
        "headline",
        "summary",
        "location",
        "country",
        "current_title",
        "current_company",
        "current_company_size",
        "current_industry",
        mode="before",
    )
    @classmethod
    def strip_text(cls, value: Any) -> str:
        return str(value).strip() if value is not None else ""


class CandidateSalaryExpectation(BaseModel):
    min: float = 0.0
    max: float = 0.0

    model_config = ConfigDict(extra="ignore")


class CandidateRedrobSignals(BaseModel):
    profile_completeness_score: float = 0.0
    signup_date: date | None = None
    last_active_date: date | None = None
    open_to_work_flag: bool = False
    profile_views_received_30d: int = 0
    applications_submitted_30d: int = 0
    recruiter_response_rate: float = 0.0
    avg_response_time_hours: float = 0.0
    skill_assessment_scores: dict[str, float] = Field(default_factory=dict)
    connection_count: int = 0
    endorsements_received: int = 0
    notice_period_days: int = 0
    expected_salary_range_inr_lpa: CandidateSalaryExpectation = Field(default_factory=CandidateSalaryExpectation)
    preferred_work_mode: str = ""
    willing_to_relocate: bool = False
    github_activity_score: float = -1.0
    search_appearance_30d: int = 0
    saved_by_recruiters_30d: int = 0
    interview_completion_rate: float = 0.0
    offer_acceptance_rate: float = -1.0
    verified_email: bool = False
    verified_phone: bool = False
    linkedin_connected: bool = False

    model_config = ConfigDict(extra="ignore")

    @field_validator("preferred_work_mode", mode="before")
    @classmethod
    def strip_text(cls, value: Any) -> str:
        return str(value).strip() if value is not None else ""


class CandidateRecord(BaseModel):
    candidate_id: str = ""
    profile: CandidateProfile = Field(default_factory=CandidateProfile)
    career_history: list[CandidateCareerHistory] = Field(default_factory=list)
    education: list[CandidateEducation] = Field(default_factory=list)
    skills: list[CandidateSkill] = Field(default_factory=list)
    certifications: list[dict[str, Any]] = Field(default_factory=list)
    languages: list[dict[str, Any]] = Field(default_factory=list)
    redrob_signals: CandidateRedrobSignals = Field(default_factory=CandidateRedrobSignals)

    model_config = ConfigDict(extra="ignore")

    @field_validator("candidate_id", mode="before")
    @classmethod
    def strip_candidate_id(cls, value: Any) -> str:
        return str(value).strip() if value is not None else ""


class NormalizedSignalSummary(BaseModel):
    profile_completeness_score: float = 0.0
    last_active_date: date | None = None
    open_to_work_flag: bool = False
    recruiter_response_rate: float = 0.0
    avg_response_time_hours: float = 0.0
    notice_period_days: int = 0
    expected_salary_min_inr_lpa: float = 0.0
    expected_salary_max_inr_lpa: float = 0.0
    preferred_work_mode: str = ""
    willing_to_relocate: bool = False
    github_activity_score: float = -1.0
    verified_email: bool = False
    verified_phone: bool = False
    linkedin_connected: bool = False
    signal_strength: float = 0.0

    model_config = ConfigDict(extra="ignore")


class NormalizedCandidate(BaseModel):
    candidate_id: str
    anonymized_name: str = ""
    current_title: str = ""
    current_company: str = ""
    current_industry: str = ""
    years_of_experience: float = 0.0
    location: str = ""
    country: str = ""
    profile_summary: str = ""
    skills: list[str] = Field(default_factory=list)
    skills_text: str = ""
    career_summary_text: str = ""
    searchable_text: str = ""
    skill_names: list[str] = Field(default_factory=list)
    skill_assessment_scores: dict[str, float] = Field(default_factory=dict)
    career_history: list[CandidateCareerHistory] = Field(default_factory=list)
    education: list[CandidateEducation] = Field(default_factory=list)
    certifications: list[dict[str, Any]] = Field(default_factory=list)
    languages: list[dict[str, Any]] = Field(default_factory=list)
    signals: NormalizedSignalSummary = Field(default_factory=NormalizedSignalSummary)
    data_quality_score: float = 0.0
    notes: list[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="ignore")


class RawCandidateCollection(BaseModel):
    candidates: list[CandidateRecord]

    model_config = ConfigDict(extra="ignore")


CandidateSkillRaw = CandidateSkill


class CandidateSkillNormalized(BaseModel):
    name: str = ""
    proficiency: str = ""
    proficiency_rank: int = 0
    endorsements: int = 0
    duration_months: int | None = None

    model_config = ConfigDict(extra="ignore")
CandidateEducationRaw = CandidateEducation
CandidateEducationNormalized = CandidateEducation
CandidateCareerEntryRaw = CandidateCareerHistory
CandidateCareerEntryNormalized = CandidateCareerHistory
CandidateProfileRaw = CandidateProfile
CandidateProfileNormalized = CandidateProfile
CandidateSalaryRangeRaw = CandidateSalaryExpectation
CandidateSignalsRaw = CandidateRedrobSignals


class CandidateSignalSnapshot(BaseModel):
    profile_completeness_score: float | None = None
    signup_date: date | None = None
    last_active_date: date | None = None
    days_since_signup: int | None = None
    days_since_last_active: int | None = None
    open_to_work_flag: bool | None = None
    profile_views_received_30d: int | None = None
    applications_submitted_30d: int | None = None
    recruiter_response_rate: float | None = None
    avg_response_time_hours: float | None = None
    skill_assessment_scores: dict[str, float] = Field(default_factory=dict)
    connection_count: int | None = None
    endorsements_received: int | None = None
    notice_period_days: int | None = None
    expected_salary_min_inr_lpa: float | None = None
    expected_salary_max_inr_lpa: float | None = None
    preferred_work_mode: str = ""
    willing_to_relocate: bool | None = None
    github_activity_score: float | None = None
    search_appearance_30d: int | None = None
    saved_by_recruiters_30d: int | None = None
    interview_completion_rate: float | None = None
    offer_acceptance_rate: float | None = None
    verified_email: bool | None = None
    verified_phone: bool | None = None
    linkedin_connected: bool | None = None

    model_config = ConfigDict(extra="ignore")
CandidateRecordRaw = CandidateRecord


class CandidateTextBundle(BaseModel):
    full_text: str = ""
    skills_text: str | None = None
    career_text: str | None = None
    education_text: str | None = None

    model_config = ConfigDict(extra="ignore")


class CandidateQualitySummary(BaseModel):
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    source_record_is_partial: bool = False

    model_config = ConfigDict(extra="ignore")


class NormalizedCandidateRecord(BaseModel):
    candidate_id: str
    profile: CandidateProfileNormalized = Field(default_factory=CandidateProfileNormalized)
    skills: list[CandidateSkillNormalized] = Field(default_factory=list)
    career_history: list[CandidateCareerEntryNormalized] = Field(default_factory=list)
    education: list[CandidateEducationNormalized] = Field(default_factory=list)
    signals: CandidateSignalSnapshot = Field(default_factory=CandidateSignalSnapshot)
    text: CandidateTextBundle = Field(default_factory=CandidateTextBundle)
    quality: CandidateQualitySummary = Field(default_factory=CandidateQualitySummary)

    model_config = ConfigDict(extra="ignore")


NormalizedCandidate = NormalizedCandidateRecord


class CandidateProfileRaw(BaseModel):
    model_config = ConfigDict(extra="ignore")

    anonymized_name: str | None = None
    headline: str | None = None
    summary: str | None = None
    location: str | None = None
    country: str | None = None
    years_of_experience: float | None = None
    current_title: str | None = None
    current_company: str | None = None
    current_company_size: str | None = None
    current_industry: str | None = None


class CandidateRecordRaw(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidate_id: str | None = None
    profile: CandidateProfileRaw | None = None
    career_history: list[CandidateCareerEntryRaw] = Field(default_factory=list)
    education: list[CandidateEducationRaw] = Field(default_factory=list)
    skills: list[CandidateSkillRaw] = Field(default_factory=list)
    certifications: list[dict[str, Any]] = Field(default_factory=list)
    languages: list[dict[str, Any]] = Field(default_factory=list)
    redrob_signals: CandidateSignalsRaw | None = None


class CandidateProfileNormalized(BaseModel):
    model_config = ConfigDict(extra="ignore")

    anonymized_name: str | None = None
    headline: str | None = None
    summary: str | None = None
    location: str | None = None
    country: str | None = None
    years_of_experience: float | None = None
    current_title: str | None = None
    current_company: str | None = None
    current_company_size: str | None = None
    current_industry: str | None = None


class CandidateSkillNormalized(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    proficiency: str | None = None
    proficiency_rank: int = 0
    endorsements: int = 0
    duration_months: int | None = None


class CandidateEducationNormalized(BaseModel):
    model_config = ConfigDict(extra="ignore")

    institution: str | None = None
    degree: str | None = None
    field_of_study: str | None = None
    start_year: int | None = None
    end_year: int | None = None
    grade: str | None = None
    tier: str | None = None


class CandidateCareerEntryNormalized(BaseModel):
    model_config = ConfigDict(extra="ignore")

    company: str | None = None
    title: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    duration_months: int | None = None
    is_current: bool = False
    industry: str | None = None
    company_size: str | None = None
    description: str | None = None


class CandidateSignalSnapshot(BaseModel):
    model_config = ConfigDict(extra="ignore")

    profile_completeness_score: float | None = None
    signup_date: date | None = None
    last_active_date: date | None = None
    days_since_signup: int | None = None
    days_since_last_active: int | None = None
    open_to_work_flag: bool | None = None
    profile_views_received_30d: int | None = None
    applications_submitted_30d: int | None = None
    recruiter_response_rate: float | None = None
    avg_response_time_hours: float | None = None
    skill_assessment_scores: dict[str, float] = Field(default_factory=dict)
    connection_count: int | None = None
    endorsements_received: int | None = None
    notice_period_days: int | None = None
    expected_salary_min_inr_lpa: float | None = None
    expected_salary_max_inr_lpa: float | None = None
    preferred_work_mode: str | None = None
    willing_to_relocate: bool | None = None
    github_activity_score: float | None = None
    search_appearance_30d: int | None = None
    saved_by_recruiters_30d: int | None = None
    interview_completion_rate: float | None = None
    offer_acceptance_rate: float | None = None
    verified_email: bool | None = None
    verified_phone: bool | None = None
    linkedin_connected: bool | None = None


class CandidateTextBundle(BaseModel):
    model_config = ConfigDict(extra="ignore")

    full_text: str
    skills_text: str | None = None
    career_text: str | None = None
    education_text: str | None = None


class CandidateQualitySummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    source_record_is_partial: bool = False


class NormalizedCandidateRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidate_id: str
    profile: CandidateProfileNormalized
    skills: list[CandidateSkillNormalized] = Field(default_factory=list)
    career_history: list[CandidateCareerEntryNormalized] = Field(default_factory=list)
    education: list[CandidateEducationNormalized] = Field(default_factory=list)
    signals: CandidateSignalSnapshot = Field(default_factory=CandidateSignalSnapshot)
    text: CandidateTextBundle
    quality: CandidateQualitySummary = Field(default_factory=CandidateQualitySummary)
