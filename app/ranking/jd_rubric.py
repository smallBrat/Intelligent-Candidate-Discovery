from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from app.services.jd_parser import parse_job_description_text


@dataclass
class JDRubric:
    job_title: str
    role_family: str
    seniority_target: str
    must_have_skills: List[str]
    nice_to_have_skills: List[str]
    disqualifiers: List[str]
    behavioral_signals: List[str]
    location_constraints: List[str]
    notice_period_constraints: Dict[str, Any]
    evaluation_priorities: List[str]
    weighting_scheme: Dict[str, float]
    experience_min_years: float | None
    experience_max_years: float | None
    source_text: str = ""
    raw_parsed: Dict[str, Any] = field(default_factory=dict)


DISQUALIFIER_PATTERNS = [
    ("pure research", "Pure research background without production deployment"),
    ("research-only", "Research-only career without production systems"),
    ("langchain", "LangChain/tutorial/demo-only AI experience"),
    ("consulting firms", "Consulting-only career (TCS/Infosys/Wipro/Accenture)"),
    ("computer vision", "CV/speech/robotics-only without NLP/IR"),
    ("title-chaser", "Frequent short-tenure title chasing"),
    ("closed-source", "Closed-source-only with no external validation"),
    ("marketing manager", "Marketing/non-technical primary role"),
    ("hasn't written production code", "No production coding in last 18 months"),
]


EVALUATION_PRIORITIES = [
    "production embeddings retrieval deployed to users",
    "hybrid retrieval and vector search operations",
    "ranking evaluation (NDCG/MRR/MAP) and offline-to-online correlation",
    "hands-on Python engineering quality",
    "shipped search/ranking/recommendation systems",
    "recruiter workflow or marketplace product context",
    "recent hands-on coding not architecture-only",
]


def _extract_disqualifiers(text: str) -> List[str]:
    lower = text.lower()
    found: List[str] = []
    for pattern, label in DISQUALIFIER_PATTERNS:
        if pattern in lower:
            found.append(label)
    if "do not want" in lower or "disqualifiers" in lower:
        found.append("Explicit JD disqualifiers present in source")
    return list(dict.fromkeys(found))


def _notice_constraints(text: str) -> Dict[str, Any]:
    lower = text.lower()
    preferred_days = 30
    if "sub-30" in lower or "sub 30" in lower:
        preferred_days = 30
    match = re.search(r"(\d+)\+?\s*day notice", lower)
    max_acceptable = int(match.group(1)) if match else 90
    return {"preferred_notice_days": preferred_days, "max_acceptable_notice_days": max_acceptable}


def build_jd_rubric(source_text: str, title_hint: str | None = None) -> JDRubric:
    parsed = parse_job_description_text(source_text, title_hint=title_hint)
    rubric = parsed.rubric
    loc = rubric.location_constraints
    locations = list(loc.preferred_locations or []) + list(loc.work_modes or [])

    weighting = {
        "production_search_ranking": 0.22,
        "embeddings_retrieval": 0.20,
        "python_engineering": 0.15,
        "evaluation_frameworks": 0.12,
        "product_company_context": 0.10,
        "behavioral_availability": 0.11,
        "nice_to_have_ml": 0.10,
    }

    return JDRubric(
        job_title=rubric.job_title or "Senior AI Engineer",
        role_family=rubric.role_family or "AI Engineering / Search & Ranking",
        seniority_target=rubric.seniority or "Senior",
        must_have_skills=list(rubric.must_have_skills or []),
        nice_to_have_skills=list(rubric.preferred_skills or []),
        disqualifiers=_extract_disqualifiers(source_text),
        behavioral_signals=list(rubric.behavioral_traits or []),
        location_constraints=locations,
        notice_period_constraints=_notice_constraints(source_text),
        evaluation_priorities=list(EVALUATION_PRIORITIES),
        weighting_scheme=weighting,
        experience_min_years=rubric.required_experience_min_years,
        experience_max_years=rubric.required_experience_max_years,
        source_text=source_text,
        raw_parsed=parsed.model_dump(mode="json"),
    )


def rubric_from_json(data: Dict[str, Any]) -> JDRubric:
    raw = data.get("raw") or {}
    rubric = data.get("rubric") or {}
    text = raw.get("source_text") or rubric.get("source_text") or ""
    if text:
        return build_jd_rubric(text)
    return build_jd_rubric("Senior AI Engineer embeddings retrieval ranking Python FAISS")
