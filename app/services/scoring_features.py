from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from app.services.scoring_config import ScoringConfig

# --- Skill aliases (shared) ---
SKILL_ALIASES: Dict[str, List[str]] = {
    "embeddings": ["embedding", "embeddings", "sentence-transformers", "sentence transformer"],
    "retrieval": ["retrieval", "retriever", "dense retrieval", "hybrid retrieval", "rag retrieval"],
    "ranking": ["ranking", "ranker", "learning-to-rank", "learning to rank", "ltr", "search ranking"],
    "vector databases": ["vector database", "vector db", "pinecone", "weaviate", "qdrant", "milvus", "faiss", "vector search"],
    "faiss": ["faiss"],
    "python": ["python"],
    "evaluation frameworks": ["evaluation framework", "offline benchmark", "a/b test", "ab test", "offline-to-online"],
    "ndcg": ["ndcg"],
    "mrr": ["mrr"],
    "map": ["mean average precision", "map@"],
    "llm fine-tuning": ["fine-tuning", "finetuning", "fine tuning", "lora", "qlora", "peft"],
    "lora": ["lora"],
    "qlora": ["qlora"],
    "peft": ["peft"],
    "xgboost": ["xgboost"],
    "distributed systems": ["distributed system", "distributed systems"],
    "open-source": ["open source", "open-source", "github"],
    "learning-to-rank": ["learning-to-rank", "learning to rank"],
}

STRONG_DOMAIN_PATTERNS: List[Tuple[str, str]] = [
    (r"recommendation system", "recommendation systems experience"),
    (r"retrieval system", "retrieval systems"),
    (r"embedding[- ]based retrieval", "embedding-based retrieval"),
    (r"hybrid retrieval", "hybrid retrieval"),
    (r"vector search", "vector search"),
    (r"search ranking", "search ranking"),
    (r"learning[- ]to[- ]rank", "learning-to-rank"),
    (r"relevance tuning", "relevance tuning"),
    (r"\bndcg\b", "NDCG evaluation"),
    (r"\bmrr\b", "MRR evaluation"),
    (r"\bfine[- ]tun", "model fine-tuning"),
    (r"ranking model", "ranking models"),
    (r"information retrieval", "information retrieval"),
    (r"\bfaiss\b", "FAISS"),
    (r"cross[- ]encoder", "cross-encoder reranking"),
]

WEAK_DOMAIN_TERMS = (
    "search",
    "ranking",
    "recommendation",
    "recruiting",
    "talent intelligence",
    "marketplace",
    "hr-tech",
    "hr tech",
    "matching",
)

MARKETING_CONTEXT_TERMS = (
    "marketing",
    "growth",
    "brand",
    "content creation",
    "campaign",
    "seo",
    "stakeholder",
    "kpi",
    "business outcomes",
    "chatgpt",
)

ALIGNED_TECHNICAL_TITLES = (
    "machine learning engineer",
    "ml engineer",
    "ai engineer",
    "applied scientist",
    "research scientist",
    "search engineer",
    "recommendation systems engineer",
    "recommendation engineer",
    "retrieval engineer",
    "nlp engineer",
    "data scientist",
)

ADJACENT_TECHNICAL_TITLES = (
    "software engineer",
    "backend engineer",
    "platform engineer",
    "data engineer",
    "mlops",
    "analytics engineer",
    "full stack",
    "fullstack",
)

AMBIGUOUS_TITLES = (
    "founder",
    "consultant",
    "product engineer",
    "technical lead",
    "architect",
)

MISALIGNED_NONTECH_TITLES = (
    "marketing manager",
    "marketing",
    "recruiter",
    "human resources",
    "hr manager",
    "civil engineer",
    "mechanical engineer",
    "business analyst",
    "sales",
    "account manager",
    "accountant",
    "customer support",
    "operations manager",
    "operations",
    "content writer",
    "brand design",
    "customer success",
)

STRONG_TECHNICAL_EVIDENCE = (
    "embedding",
    "retrieval",
    "ranking system",
    "recommendation system",
    "vector database",
    "faiss",
    "ndcg",
    "cross-encoder",
    "machine learning",
    "pytorch",
    "tensorflow",
    "production ml",
    "ml engineer",
)


@dataclass
class SkillFitResult:
    score: float
    matched: List[str]
    missing: List[str]


@dataclass
class RoleAnalysis:
    role_family: str
    role_alignment_level: str  # aligned_technical | adjacent_technical | ambiguous | misaligned_nontechnical
    role_fit_score: float
    role_penalty_applied: float
    role_evidence: List[str]
    transition_detected: bool


@dataclass
class DomainFitResult:
    domain_fit_score: float
    domain_evidence_strong: List[str]
    domain_evidence_weak: List[str]
    domain_fit_reason: str


@dataclass
class ContradictionResult:
    contradiction_flags: List[str]
    contradiction_penalty: float
    contradiction_reason: str


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _normalize_token(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _candidate_search_blob(record: Mapping[str, Any]) -> str:
    profile = record.get("profile") or {}
    parts = [
        profile.get("headline"),
        profile.get("summary"),
        profile.get("current_title"),
        (record.get("text") or {}).get("full_text"),
        (record.get("text") or {}).get("skills_text"),
        (record.get("text") or {}).get("career_text"),
    ]
    skill_names = [s.get("name") for s in record.get("skills") or [] if isinstance(s, dict)]
    parts.append("; ".join(skill_names))
    return _normalize_token(" ".join(p for p in parts if p))


def _technical_evidence_blob(record: Mapping[str, Any]) -> str:
    """Prefer career, skills, and ML-relevant profile fields over generic summary."""
    profile = record.get("profile") or {}
    parts = [
        profile.get("current_title"),
        profile.get("headline"),
        (record.get("text") or {}).get("skills_text"),
        (record.get("text") or {}).get("career_text"),
    ]
    for entry in record.get("career_history") or []:
        if isinstance(entry, dict):
            parts.append(entry.get("title"))
            parts.append(entry.get("description"))
    skill_names = [s.get("name") for s in record.get("skills") or [] if isinstance(s, dict)]
    parts.append("; ".join(skill_names))
    return _normalize_token(" ".join(p for p in parts if p))


def _primary_title_blob(record: Mapping[str, Any]) -> str:
    profile = record.get("profile") or {}
    return _normalize_token(
        " ".join(
            [
                str(profile.get("current_title") or ""),
                str(profile.get("headline") or ""),
            ]
        )
    )


def _skill_match_terms(skill: str) -> List[str]:
    key = _normalize_token(skill)
    return [_normalize_token(t) for t in SKILL_ALIASES.get(key, [key])]


def _term_in_blob(term: str, blob: str) -> bool:
    if term == "map":
        return re.search(r"\bmap\b", blob) is not None
    if len(term) <= 4:
        return re.search(rf"\b{re.escape(term)}\b", blob) is not None
    return term in blob


def _skill_names_set(record: Mapping[str, Any]) -> set[str]:
    names = set()
    for s in record.get("skills") or []:
        if isinstance(s, dict) and s.get("name"):
            names.add(_normalize_token(s["name"]))
    return names


def _skills_and_career_blob(record: Mapping[str, Any]) -> str:
    parts: List[str] = []
    for entry in record.get("career_history") or []:
        if isinstance(entry, dict):
            parts.extend([entry.get("title"), entry.get("description")])
    skill_names = [s.get("name") for s in record.get("skills") or [] if isinstance(s, dict)]
    parts.append("; ".join(skill_names))
    parts.append((record.get("text") or {}).get("skills_text"))
    parts.append((record.get("text") or {}).get("career_text"))
    return _normalize_token(" ".join(p for p in parts if p))


def compute_skill_fit(
    required_skills: Sequence[str],
    record: Mapping[str, Any],
    *,
    evidence_source: str = "full",
) -> SkillFitResult:
    if not required_skills:
        return SkillFitResult(1.0, [], [])
    if evidence_source == "technical":
        blob = _technical_evidence_blob(record)
    elif evidence_source == "skills_career_only":
        blob = _skills_and_career_blob(record)
    else:
        blob = _candidate_search_blob(record)
    skill_names = _skill_names_set(record)
    matched: List[str] = []
    missing: List[str] = []
    for skill in required_skills:
        terms = _skill_match_terms(skill)
        key = _normalize_token(skill)
        if key in skill_names or any(_term_in_blob(t, blob) for t in terms):
            matched.append(skill)
        else:
            missing.append(skill)
    score = len(matched) / len(required_skills)
    return SkillFitResult(score, matched, missing)


def compute_critical_skill_fit(
    critical_skills: Sequence[str],
    record: Mapping[str, Any],
    role: RoleAnalysis,
) -> SkillFitResult:
    if role.role_alignment_level == "misaligned_nontechnical" and not role.transition_detected:
        return compute_skill_fit(critical_skills, record, evidence_source="skills_career_only")
    return compute_skill_fit(critical_skills, record, evidence_source="technical")


def derive_skill_buckets(
    must_have_skills: Sequence[str],
    preferred_skills: Sequence[str],
    config: ScoringConfig,
) -> Tuple[List[str], List[str], List[str]]:
    critical: List[str] = []
    regular: List[str] = []
    for skill in must_have_skills:
        if _normalize_token(skill) in config.critical_skill_names:
            critical.append(skill)
        else:
            regular.append(skill)
    return critical, regular, list(preferred_skills)


def compute_experience_fit(
    years: float | None,
    min_years: float | None,
    max_years: float | None,
) -> float:
    if years is None or years <= 0:
        return 0.3
    if min_years is None and max_years is None:
        return 1.0
    lo = min_years if min_years is not None else 0.0
    hi = max_years if max_years is not None else lo + 20.0
    if lo <= years <= hi:
        return 1.0
    if years < lo:
        gap = lo - years
        return _clamp(1.0 - gap / max(lo, 1.0))
    gap = years - hi
    return _clamp(1.0 - gap / 5.0)


def _has_strong_technical_evidence(record: Mapping[str, Any]) -> bool:
    blob = _technical_evidence_blob(record)
    hits = [t for t in STRONG_TECHNICAL_EVIDENCE if t in blob]
    return len(hits) >= 2


def _title_contains_any(text: str, titles: Sequence[str]) -> str | None:
    for t in titles:
        if t in text:
            return t
    return None


def analyze_role(record: Mapping[str, Any]) -> RoleAnalysis:
    primary = _primary_title_blob(record)
    tech_blob = _technical_evidence_blob(record)
    transition = False
    evidence: List[str] = []

    misaligned_hit = _title_contains_any(primary, MISALIGNED_NONTECH_TITLES)
    aligned_hit = _title_contains_any(primary, ALIGNED_TECHNICAL_TITLES)
    adjacent_hit = _title_contains_any(primary, ADJACENT_TECHNICAL_TITLES)
    ambiguous_hit = _title_contains_any(primary, AMBIGUOUS_TITLES)

    strong_tech = _has_strong_technical_evidence(record)

    if aligned_hit:
        level = "aligned_technical"
        family = aligned_hit
        score = 1.0
        evidence.append(f"aligned technical role: {aligned_hit}")
    elif adjacent_hit:
        level = "adjacent_technical"
        family = adjacent_hit
        score = 0.75 if strong_tech else 0.55
        evidence.append(f"adjacent technical role: {adjacent_hit}")
        if strong_tech:
            evidence.append("supported by concrete ML/search/retrieval evidence")
    elif misaligned_hit and not strong_tech:
        level = "misaligned_nontechnical"
        family = misaligned_hit
        score = 0.0
        evidence.append(f"misaligned non-technical role: {misaligned_hit}")
    elif misaligned_hit and strong_tech:
        level = "adjacent_technical"
        family = f"{misaligned_hit} (transitioning)"
        score = 0.5
        transition = True
        evidence.append(f"primary title {misaligned_hit} but technical transition evidence present")
    elif ambiguous_hit:
        level = "ambiguous"
        family = ambiguous_hit
        score = 0.6 if strong_tech else 0.35
        evidence.append(f"ambiguous role: {ambiguous_hit}")
    elif strong_tech:
        level = "aligned_technical"
        family = "technical (inferred from evidence)"
        score = 0.85
        evidence.append("technical role inferred from skills and career evidence")
    else:
        level = "ambiguous"
        family = "unknown"
        score = 0.4
        evidence.append("role fit unclear from title and evidence")

    penalty = 0.0
    if level == "misaligned_nontechnical":
        penalty = 1.0
    elif level == "ambiguous" and not strong_tech:
        penalty = 0.35

    return RoleAnalysis(
        role_family=family,
        role_alignment_level=level,
        role_fit_score=score,
        role_penalty_applied=penalty,
        role_evidence=evidence,
        transition_detected=transition,
    )


def _in_marketing_context(blob: str, term: str) -> bool:
    idx = blob.find(term)
    if idx < 0:
        return False
    window = blob[max(0, idx - 80) : idx + len(term) + 80]
    return any(m in window for m in MARKETING_CONTEXT_TERMS)


def compute_domain_fit_evidence(
    domain_preferences: Sequence[str],
    record: Mapping[str, Any],
    config: ScoringConfig,
) -> DomainFitResult:
    tech_blob = _technical_evidence_blob(record)
    strong: List[str] = []
    for pattern, label in STRONG_DOMAIN_PATTERNS:
        match = re.search(pattern, tech_blob)
        if match and not _in_marketing_context(tech_blob, match.group(0)):
            strong.append(label)

    weak: List[str] = []
    for term in WEAK_DOMAIN_TERMS:
        if term in tech_blob and not _in_marketing_context(tech_blob, term):
            weak.append(term)

    # Rubric-specific domain only if supported by strong or technical context
    rubric_hits: List[str] = []
    for d in domain_preferences:
        dn = _normalize_token(d)
        if dn in tech_blob and not _in_marketing_context(tech_blob, dn):
            if strong or any(t in tech_blob for t in STRONG_TECHNICAL_EVIDENCE):
                rubric_hits.append(d)

    strong_score = min(1.0, len(strong) / 2.0)
    weak_score = min(config.max_weak_domain_contribution, len(weak) * 0.08)
    rubric_score = min(0.2, len(rubric_hits) * 0.1)
    total = _clamp(strong_score * 0.75 + weak_score + rubric_score)

    if strong:
        reason = f"Strong domain evidence: {', '.join(strong[:4])}"
    elif weak and not _in_marketing_context(tech_blob, weak[0]):
        reason = f"Weak domain signals only: {', '.join(weak[:3])}"
    else:
        reason = "No credible technical domain evidence"

    return DomainFitResult(
        domain_fit_score=total,
        domain_evidence_strong=strong,
        domain_evidence_weak=weak,
        domain_fit_reason=reason,
    )


def calibrate_rerank_score(raw: float, config: ScoringConfig) -> float:
    if raw <= config.rerank_reject_below:
        return 0.0
    if raw >= config.rerank_strong_threshold:
        return 1.0
    if raw <= config.rerank_weak_threshold:
        return _clamp((raw - config.rerank_reject_below) / (config.rerank_weak_threshold - config.rerank_reject_below) * 0.35)
    return _clamp(
        0.35
        + (raw - config.rerank_weak_threshold)
        / (config.rerank_strong_threshold - config.rerank_weak_threshold)
        * 0.65
    )


def calibrate_retrieval_score(raw: float, config: ScoringConfig) -> float:
    return _clamp((raw - config.retrieval_floor) / (config.retrieval_ceiling - config.retrieval_floor))


def compute_profile_confidence(
    record: Mapping[str, Any],
    config: ScoringConfig,
    *,
    apply: bool,
) -> Tuple[float, List[str]]:
    if not apply:
        return 0.0, ["profile confidence not applied (ineligible or rejected)"]

    signals = record.get("signals") or {}
    notes: List[str] = []
    completeness = float(signals.get("profile_completeness_score") or 0.0)
    completeness_norm = _clamp(completeness / 100.0)
    response_rate = signals.get("recruiter_response_rate")
    response_norm = 0.5 if response_rate is None else _clamp(float(response_rate))
    days_inactive = signals.get("days_since_last_active")
    availability = 1.0
    if days_inactive is not None and int(days_inactive) > config.availability_inactive_days:
        availability = 0.4
        notes.append(f"inactive ~{days_inactive}d")
    if response_rate is not None and float(response_rate) < config.low_response_rate_threshold:
        response_norm = min(response_norm, 0.35)
    score = _clamp(0.6 * completeness_norm + 0.25 * response_norm + 0.15 * availability)
    return score, notes


def detect_contradictions(
    *,
    role: RoleAnalysis,
    critical: SkillFitResult,
    must: SkillFitResult,
    domain: DomainFitResult,
    retrieval_cal: float,
    rerank_cal: float,
    profile_conf: float,
    raw_retrieval: float,
    raw_rerank: float,
    config: ScoringConfig,
) -> ContradictionResult:
    flags: List[str] = []
    penalty = 0.0
    reasons: List[str] = []

    if (retrieval_cal >= 0.5 or rerank_cal >= 0.5) and len(critical.matched) == 0:
        flags.append("high_semantic_zero_critical_skills")
        penalty += config.penalty_zero_critical_high_semantic
        reasons.append("high semantic similarity but zero critical skill evidence")

    if role.role_alignment_level == "misaligned_nontechnical" and rerank_cal >= 0.3:
        flags.append("role_mismatch_elevated_rerank")
        penalty += config.penalty_role_mismatch_high_rerank
        reasons.append("rerank score elevated despite non-technical role family")

    if domain.domain_fit_score >= 0.2 and len(critical.matched) == 0 and must.score < 0.2:
        flags.append("generic_domain_no_technical_evidence")
        penalty += config.penalty_generic_domain_no_skills
        reasons.append("domain overlap without technical skill evidence")

    if profile_conf >= 0.7 and must.score < 0.2 and role.role_fit_score < 0.5:
        flags.append("high_profile_confidence_low_fit")
        penalty += config.penalty_high_confidence_low_fit
        reasons.append("complete/responsive profile but poor job fit")

    if raw_retrieval >= 0.62 and len(critical.matched) == 0 and role.role_alignment_level == "misaligned_nontechnical":
        flags.append("retrieval_trap")
        penalty += config.penalty_zero_critical_high_semantic * 0.5
        reasons.append("retrieval keyword trap on misaligned profile")

    return ContradictionResult(
        contradiction_flags=flags,
        contradiction_penalty=_clamp(penalty, 0.0, 0.6),
        contradiction_reason="; ".join(reasons) if reasons else "",
    )
