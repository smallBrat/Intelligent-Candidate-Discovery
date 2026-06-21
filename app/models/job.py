from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RawJobDescription(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_text: str = ""
    source_path: str | None = None
    title_hint: str | None = None


class JobLocationConstraint(BaseModel):
    model_config = ConfigDict(extra="ignore")

    preferred_locations: list[str] = Field(default_factory=list)
    work_modes: list[str] = Field(default_factory=list)
    remote_allowed: bool | None = None
    relocation_supported: bool | None = None


class JobCompensationConstraint(BaseModel):
    model_config = ConfigDict(extra="ignore")

    currency: str | None = "INR"
    min_value: float | None = None
    max_value: float | None = None
    period: str | None = "annual"


class NormalizedJobRubric(BaseModel):
    model_config = ConfigDict(extra="ignore")

    job_title: str | None = None
    role_family: str | None = None
    seniority: str | None = None
    must_have_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    required_experience_min_years: float | None = None
    required_experience_max_years: float | None = None
    domain_preferences: list[str] = Field(default_factory=list)
    education_preferences: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    behavioral_traits: list[str] = Field(default_factory=list)
    location_constraints: JobLocationConstraint = Field(default_factory=JobLocationConstraint)
    compensation_constraints: JobCompensationConstraint = Field(default_factory=JobCompensationConstraint)
    source_text: str | None = None
    source_title_line: str | None = None
    parsing_notes: list[str] = Field(default_factory=list)


class JobRubricParseEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title_line: str | None = None
    experience_line: str | None = None
    location_line: str | None = None
    skill_lines: list[str] = Field(default_factory=list)
    responsibility_lines: list[str] = Field(default_factory=list)
    behavior_lines: list[str] = Field(default_factory=list)
    compensation_lines: list[str] = Field(default_factory=list)


class ParsedJobDescription(BaseModel):
    model_config = ConfigDict(extra="ignore")

    raw: RawJobDescription = Field(default_factory=RawJobDescription)
    rubric: NormalizedJobRubric = Field(default_factory=NormalizedJobRubric)
    evidence: JobRubricParseEvidence = Field(default_factory=JobRubricParseEvidence)
