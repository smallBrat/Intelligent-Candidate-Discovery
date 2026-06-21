from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping

CONSULTING_COMPANIES = (
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini", "mindtree",
    "hcl", "tech mahindra", "deloitte consulting", "ey ", "kpmg",
)

PRODUCT_INDICATORS = (
    "product company", "saas", "startup", "series a", "series b", "scale-up",
    "marketplace", "platform product", "0-1", "founding",
)

RESEARCH_INDICATORS = (
    "phd", "postdoc", "research scientist", "research fellow", "academic",
    "university lab", "thesis", "publication", "journal",
)

PRODUCTION_ML_PATTERNS = (
    r"production ml",
    r"production deployment",
    r"deployed to (?:real )?users",
    r"shipped (?:a |to )",
    r"in production",
    r"serving \d",
    r"live (?:system|product|feature)",
)

SEARCH_RANK_PATTERNS = (
    r"recommendation system",
    r"retrieval system",
    r"search ranking",
    r"learning-to-rank",
    r"learning to rank",
    r"ranking model",
    r"hybrid retrieval",
    r"embedding-based retrieval",
    r"vector search",
    r"relevance tuning",
    r"two-tower",
    r"cross-encoder",
)

EMBEDDING_RETRIEVAL_PATTERNS = (
    r"\bembedding",
    r"dense retrieval",
    r"sentence-transformer",
    r"vector (?:database|db|index)",
    r"\bfaiss\b",
    r"\bpinecone\b",
    r"\bweaviate\b",
    r"\bqdrant\b",
    r"\bmilvus\b",
)

EVAL_PATTERNS = (r"\bndcg\b", r"\bmrr\b", r"\bmap\b", r"offline benchmark", r"a/b test", r"offline-to-online")

LANGCHAIN_ONLY_PATTERNS = (r"\blangchain\b", r"\blang chain\b", r"chatgpt tutorial", r"openai api demo")

CV_ONLY_PATTERNS = (r"computer vision", r"\bcv\b", r"speech recognition", r"robotics", r"image classification")

NON_TECH_TITLES = (
    "marketing manager", "marketing", "recruiter", "hr manager", "human resources",
    "civil engineer", "mechanical engineer", "business analyst", "accountant",
    "customer support", "operations manager", "content writer", "brand design",
    "sales manager", "account manager",
)

ML_TITLES = (
    "machine learning", "ml engineer", "ai engineer", "data scientist",
    "search engineer", "recommendation", "retrieval", "applied scientist", "nlp",
)


@dataclass
class CandidateEvidence:
    candidate_id: str
    years_experience: float
    current_title: str
    current_company: str
    current_industry: str
    company_types: List[str]
    production_ml_evidence: List[str]
    embedding_retrieval_evidence: List[str]
    python_evidence: List[str]
    eval_framework_evidence: List[str]
    search_ranking_evidence: List[str]
    ltr_evidence: List[str]
    llm_finetune_evidence: List[str]
    product_company_evidence: List[str]
    consulting_only: bool
    research_only_signal: bool
    langchain_only_signal: bool
    self_learner_only_signal: bool
    cv_only_no_nlp: bool
    recent_coding_signal: float
    title_chaser_signal: float
    external_validation: List[str]
    location: str
    willing_to_relocate: bool
    notice_period_days: int | None
    days_since_active: int | None
    recruiter_response_rate: float | None
    profile_completeness: float
    open_to_work: bool
    positive_snippets: List[str] = field(default_factory=list)
    negative_snippets: List[str] = field(default_factory=list)


def _blob(record: Mapping[str, Any]) -> str:
    profile = record.get("profile") or {}
    parts = [
        profile.get("headline"),
        profile.get("summary"),
        profile.get("current_title"),
        (record.get("text") or {}).get("full_text"),
        (record.get("text") or {}).get("career_text"),
        (record.get("text") or {}).get("skills_text"),
    ]
    for entry in record.get("career_history") or []:
        if isinstance(entry, dict):
            parts.extend([entry.get("title"), entry.get("description"), entry.get("company")])
    for skill in record.get("skills") or []:
        if isinstance(skill, dict) and skill.get("name"):
            parts.append(skill["name"])
    return " ".join(p for p in parts if p).lower()


def _find_patterns(blob: str, patterns: tuple) -> List[str]:
    hits = []
    for p in patterns:
        if re.search(p, blob):
            hits.append(p.replace(r"\b", "").replace("\\", ""))
    return hits[:8]


def _company_type(company: str, industry: str) -> str:
    c = (company or "").lower()
    ind = (industry or "").lower()
    if any(x in c for x in CONSULTING_COMPANIES):
        return "consulting"
    if any(x in ind for x in ("it services", "consulting")):
        return "consulting"
    if any(x in c + ind for x in ("saas", "software", "ai", "tech", "platform")):
        return "product_tech"
    return "other"


def parse_candidate_evidence(record: Mapping[str, Any]) -> CandidateEvidence:
    profile = record.get("profile") or {}
    signals = record.get("signals") or {}
    blob = _blob(record)

    years = float(profile.get("years_of_experience") or 0.0)
    title = str(profile.get("current_title") or "")
    company = str(profile.get("current_company") or "")
    industry = str(profile.get("current_industry") or "")

    company_types: List[str] = []
    for entry in record.get("career_history") or []:
        if isinstance(entry, dict):
            company_types.append(_company_type(str(entry.get("company") or ""), str(entry.get("industry") or "")))
    company_types.append(_company_type(company, industry))

    consulting_roles = sum(1 for t in company_types if t == "consulting")
    product_roles = sum(1 for t in company_types if t == "product_tech")
    consulting_only = consulting_roles > 0 and product_roles == 0 and len(company_types) >= 2

    research_hits = sum(1 for p in RESEARCH_INDICATORS if p in blob)
    production_hits = len(_find_patterns(blob, PRODUCTION_ML_PATTERNS))
    research_only = research_hits >= 2 and production_hits == 0

    langchain_hits = len(_find_patterns(blob, LANGCHAIN_ONLY_PATTERNS))
    search_hits = len(_find_patterns(blob, SEARCH_RANK_PATTERNS))
    langchain_only = langchain_hits >= 2 and search_hits == 0 and production_hits == 0

    self_learner_only = (
        "haven't done it in a professional capacity" in blob
        or "have not done it in a professional capacity" in blob
        or ("self-learner" in blob and production_hits == 0 and search_hits == 0)
    )

    cv_hits = len(_find_patterns(blob, CV_ONLY_PATTERNS))
    nlp_hits = sum(1 for t in ("nlp", "retrieval", "ranking", "embedding", "ir ", "information retrieval") if t in blob)
    cv_only = cv_hits >= 2 and nlp_hits == 0

    # Recent coding: active + technical title + not architecture-only
    days_active = signals.get("days_since_last_active")
    recent_coding = 0.5
    if days_active is not None:
        if int(days_active) <= 45:
            recent_coding = 0.9
        elif int(days_active) <= 120:
            recent_coding = 0.7
        elif int(days_active) <= 180:
            recent_coding = 0.5
        else:
            recent_coding = 0.2
    if "architecture" in title.lower() and "engineer" not in title.lower():
        recent_coding *= 0.6
    if any(t in title.lower() for t in ML_TITLES):
        recent_coding = min(1.0, recent_coding + 0.15)

    # Title chaser: many short roles
    durations = []
    for entry in record.get("career_history") or []:
        if isinstance(entry, dict) and entry.get("duration_months"):
            durations.append(int(entry["duration_months"]))
    short_roles = sum(1 for d in durations if d < 20)
    title_chaser = min(1.0, short_roles / max(len(durations), 1))

    external: List[str] = []
    gh = signals.get("github_activity_score")
    if gh is not None and float(gh) > 5:
        external.append("github activity")
    if "open source" in blob or "open-source" in blob:
        external.append("open-source mention")
    if re.search(r"paper|publication|talk|conference", blob):
        external.append("public validation")

    pos: List[str] = []
    neg: List[str] = []
    if any(t in title.lower() for t in ML_TITLES):
        pos.append(f"ML-aligned title: {title}")
    if any(t in title.lower() for t in NON_TECH_TITLES):
        neg.append(f"Non-technical title: {title}")

    return CandidateEvidence(
        candidate_id=str(record.get("candidate_id") or ""),
        years_experience=years,
        current_title=title,
        current_company=company,
        current_industry=industry,
        company_types=list(dict.fromkeys(company_types)),
        production_ml_evidence=_find_patterns(blob, PRODUCTION_ML_PATTERNS),
        embedding_retrieval_evidence=_find_patterns(blob, EMBEDDING_RETRIEVAL_PATTERNS),
        python_evidence=["python"] if re.search(r"\bpython\b", blob) else [],
        eval_framework_evidence=_find_patterns(blob, EVAL_PATTERNS),
        search_ranking_evidence=_find_patterns(blob, SEARCH_RANK_PATTERNS),
        ltr_evidence=_find_patterns(blob, (r"learning-to-rank", r"ltr", r"xgboost rank")),
        llm_finetune_evidence=_find_patterns(blob, (r"fine-tun", r"\blora\b", r"\bqlora\b", r"peft")),
        product_company_evidence=[p for p in PRODUCT_INDICATORS if p in blob],
        consulting_only=consulting_only,
        research_only_signal=research_only,
        langchain_only_signal=langchain_only,
        self_learner_only_signal=self_learner_only,
        cv_only_no_nlp=cv_only,
        recent_coding_signal=recent_coding,
        title_chaser_signal=title_chaser,
        external_validation=external,
        location=str(profile.get("location") or ""),
        willing_to_relocate=bool(signals.get("willing_to_relocate")),
        notice_period_days=signals.get("notice_period_days"),
        days_since_active=int(days_active) if days_active is not None else None,
        recruiter_response_rate=float(signals["recruiter_response_rate"]) if signals.get("recruiter_response_rate") is not None else None,
        profile_completeness=float(signals.get("profile_completeness_score") or 0.0),
        open_to_work=bool(signals.get("open_to_work_flag")),
        positive_snippets=pos,
        negative_snippets=neg,
    )
