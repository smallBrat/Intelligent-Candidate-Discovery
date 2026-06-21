from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.models.job import (
    JobCompensationConstraint,
    JobLocationConstraint,
    JobRubricParseEvidence,
    NormalizedJobRubric,
    ParsedJobDescription,
    RawJobDescription,
)
from app.utils.text import join_nonempty, normalize_whitespace, to_float


# Enhanced patterns for the specific Senior AI Engineer JD
ROLE_FAMILY_KEYWORDS: list[tuple[str, str]] = [
    ("AI engineering", "AI Engineering"),
    ("machine learning", "Machine Learning"),
    ("ml engineer", "Machine Learning"),
    ("artificial intelligence", "AI Engineering"),
    ("ai", "AI Engineering"),
    ("recommender", "Search & Recommendation"),
    ("ranking", "Search & Recommendation"),
    ("retrieval", "Search & Recommendation"),
    ("search", "Search & Recommendation"),
    ("platform", "Platform Engineering"),
    ("backend", "Backend Engineering"),
    ("data", "Data Engineering"),
]

SENIORITY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Order matters: more specific patterns first
    (re.compile(r"\bprincipal\b", re.IGNORECASE), "Principal"),
    (re.compile(r"\bstaff\b", re.IGNORECASE), "Staff"),
    (re.compile(r"\bsenior\b", re.IGNORECASE), "Senior"),
    (re.compile(r"\blead\b", re.IGNORECASE), "Lead"),
    (re.compile(r"\bmanager\b", re.IGNORECASE), "Manager"),
    (re.compile(r"\bfounding team\b", re.IGNORECASE), "Founding"),
]

# Must-have skills from JD: "Things you absolutely need"
MUST_HAVE_SKILL_PATTERNS: list[tuple[str, str]] = [
    ("embeddings", "Embeddings"),
    ("retrieval", "Retrieval"),
    ("ranking", "Ranking"),
    ("vector databases", "Vector databases"),
    ("vector database", "Vector databases"),
    ("faiss", "FAISS"),
    ("python", "Python"),
    ("evaluation frameworks", "Evaluation frameworks"),
    ("ndcg", "NDCG"),
    ("mrr", "MRR"),
    ("map", "MAP"),
]

# Nice-to-have skills from JD: "Things we'd like you to have"
PREFERRED_SKILL_PATTERNS: list[tuple[str, str]] = [
    ("llm fine-tuning", "LLM fine-tuning"),
    ("lora", "LoRA"),
    ("qlora", "QLoRA"),
    ("peft", "PEFT"),
    ("xgboost", "XGBoost"),
    ("distributed systems", "Distributed systems"),
    ("open-source", "Open-source"),
    ("learning-to-rank", "Learning-to-rank"),
]

# Domain preferences
DOMAIN_PATTERNS: list[tuple[str, str]] = [
    ("recruiting", "recruiting"),
    ("talent intelligence", "talent intelligence"),
    ("search", "search"),
    ("ranking", "ranking"),
    ("recommendation", "recommendation"),
    ("hr-tech", "hr-tech"),
    ("marketplace", "marketplace"),
]

# Behavioral traits
BEHAVIORAL_PATTERNS: list[tuple[str, str]] = [
    ("async-first", "async-first communication"),
    ("write a lot", "strong written communication"),
    ("disagree openly", "open disagreement culture"),
    ("decide quickly", "fast decision-making"),
    ("ship a working ranker", "pragmatic shipping mindset"),
    ("scrappy", "scrappy product-engineering"),
    ("production deployment", "production deployment experience"),
]

# Location patterns
LOCATION_PATTERNS: list[tuple[str, str]] = [
    ("pune", "Pune"),
    ("noida", "Noida"),
    ("hyderabad", "Hyderabad"),
    ("mumbai", "Mumbai"),
    ("delhi", "Delhi NCR"),
    ("bangalore", "Bangalore"),
    ("chennai", "Chennai"),
    ("gurgaon", "Gurgaon"),
    ("remote", "Remote"),
    ("hybrid", "Hybrid"),
    ("onsite", "Onsite"),
]


def _detect_role_family(text: str) -> str:
    lower = text.lower()
    for keyword, family in ROLE_FAMILY_KEYWORDS:
        if keyword in lower:
            return family
    return "AI Engineering"


def _detect_seniority(text: str) -> str:
    """Detect seniority level from JD text.

    Looks for the level in the job title line first, then falls back
    to scanning the full text.  This avoids false positives from
    sections like 'title-chasers' that mention 'Principal' or 'Staff'.
    """
    # First, try to find seniority in the title line
    title_line = text.strip().split("\n")[0].lower()
    for pattern, level in SENIORITY_PATTERNS:
        if pattern.search(title_line):
            return level

    # Fall back to scanning the "What we mean by" section
    lower = text.lower()
    # Look for explicit seniority mentions in context
    if re.search(r"\bsenior\b.*\bengineer\b", lower) or re.search(r"\bengineer\b.*\bsenior\b", lower):
        return "Senior"
    if re.search(r"\bstaff\b.*\bengineer\b", lower):
        return "Staff"
    if re.search(r"\bprincipal\b.*\bengineer\b", lower):
        return "Principal"

    # Default for this JD
    return "Senior"


def _extract_experience_years(text: str) -> tuple[float | None, float | None]:
    # Look for patterns like "5-9 years", "5–9 years", "5 to 9 years"
    patterns = [
        r"(\d+)\s*[-–]\s*(\d+)\s*years?",
        r"(\d+)\s*to\s*(\d+)\s*years?",
        r"(\d+)\+?\s*years?",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            if len(m.groups()) == 2:
                return float(m.group(1)), float(m.group(2))
            else:
                return float(m.group(1)), None
    return None, None


def _extract_skills(text: str) -> tuple[list[str], list[str]]:
    lower = text.lower()
    must_have: list[str] = []
    preferred: list[str] = []
    for keyword, label in MUST_HAVE_SKILL_PATTERNS:
        if keyword in lower:
            must_have.append(label)
    for keyword, label in PREFERRED_SKILL_PATTERNS:
        if keyword in lower:
            preferred.append(label)
    # Deduplicate preserving order
    must_have = list(dict.fromkeys(must_have))
    preferred = list(dict.fromkeys(preferred))
    return must_have, preferred


def _extract_domains(text: str) -> list[str]:
    lower = text.lower()
    domains: list[str] = []
    for keyword, label in DOMAIN_PATTERNS:
        if keyword in lower:
            domains.append(label)
    return list(dict.fromkeys(domains))


def _extract_behavioral_traits(text: str) -> list[str]:
    lower = text.lower()
    traits: list[str] = []
    for keyword, label in BEHAVIORAL_PATTERNS:
        if keyword in lower:
            traits.append(label)
    return list(dict.fromkeys(traits))


def _extract_locations(text: str) -> tuple[list[str], list[str]]:
    lower = text.lower()
    preferred: list[str] = []
    work_modes: list[str] = []
    for keyword, label in LOCATION_PATTERNS:
        if keyword in lower:
            if label in ("Remote", "Hybrid", "Onsite"):
                work_modes.append(label)
            else:
                preferred.append(label)
    return list(dict.fromkeys(preferred)), list(dict.fromkeys(work_modes))


def _extract_responsibilities(text: str) -> list[str]:
    """Extract responsibility bullet points from the JD."""
    lines = text.split("\n")
    resp_lines: list[str] = []
    in_responsibilities = False
    for line in lines:
        stripped = line.strip().lower()
        if "what you'd actually be doing" in stripped or "responsibilities" in stripped:
            in_responsibilities = True
            continue
        if in_responsibilities and stripped.startswith("#"):
            break
        if in_responsibilities and stripped:
            resp_lines.append(line.strip())
    return resp_lines[:10]


def _clean_title(raw_title: str) -> str:
    """Clean BOM and common prefixes from JD title."""
    # Strip BOM
    cleaned = raw_title.lstrip("\ufeff")
    # Strip markdown bold/italic markers from start and end
    cleaned = re.sub(r"^[*_]+", "", cleaned)
    cleaned = re.sub(r"[*_]+$", "", cleaned)
    cleaned = cleaned.strip()
    # Strip common prefixes
    for prefix in ("Job Description:", "Job Description :"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
    return cleaned


def _extract_title(text: str, title_hint: str | None = None) -> str:
    """Extract a clean job title from the JD text."""
    if title_hint:
        return _clean_title(title_hint)
    first_line = text.strip().split("\n")[0]
    cleaned = _clean_title(first_line)
    if len(cleaned) > 80:
        cleaned = cleaned[:80]
    return cleaned


def parse_job_description_text(text: str, title_hint: str | None = None) -> ParsedJobDescription:
    """Parse free-text JD into a structured ParsedJobDescription."""
    raw = RawJobDescription(source_text=text, title_hint=title_hint)

    role_family = _detect_role_family(text)
    seniority = _detect_seniority(text)
    must_have, preferred = _extract_skills(text)
    domains = _extract_domains(text)
    behavioral = _extract_behavioral_traits(text)
    locations, work_modes = _extract_locations(text)
    resp_lines = _extract_responsibilities(text)
    exp_min, exp_max = _extract_experience_years(text)
    title = _extract_title(text, title_hint)

    # Determine remote_allowed from JD text
    # JD says: "Pune/Noida, India (Hybrid — flexible cadence)" and
    # "we don't sponsor work visas" — so fully remote is not allowed
    lower = text.lower()
    remote_allowed = False  # Default: this is a hybrid/onsite role
    if "remote" in lower and "outside india" in lower and "case-by-case" in lower:
        # Outside India is case-by-case, not fully remote
        remote_allowed = False
    elif "remote" in lower and "hybrid" not in lower:
        remote_allowed = True

    # Build parsing notes
    parsing_notes: list[str] = []
    if exp_min is not None:
        parsing_notes.append(f"Experience range detected: {exp_min}-{exp_max} years")
    if locations:
        parsing_notes.append(f"Preferred locations: {', '.join(locations)}")
    if behavioral:
        parsing_notes.append(f"Behavioral traits detected: {len(behavioral)} signals")

    rubric = NormalizedJobRubric(
        job_title=title,
        role_family=role_family,
        seniority=seniority,
        must_have_skills=must_have,
        preferred_skills=preferred,
        required_experience_min_years=exp_min,
        required_experience_max_years=exp_max,
        domain_preferences=domains,
        responsibilities=resp_lines,
        behavioral_traits=behavioral,
        location_constraints=JobLocationConstraint(
            preferred_locations=locations,
            work_modes=work_modes,
            remote_allowed=remote_allowed,
        ),
        parsing_notes=parsing_notes,
    )

    evidence = JobRubricParseEvidence(
        title_line=title,
        skill_lines=must_have + preferred,
        responsibility_lines=resp_lines,
        behavior_lines=behavioral,
    )

    return ParsedJobDescription(raw=raw, rubric=rubric, evidence=evidence)


def parse_job_description_file(path: Path, title_hint: str | None = None) -> ParsedJobDescription:
    """Parse a JD file into a structured ParsedJobDescription."""
    text = path.read_text(encoding="utf-8")
    return parse_job_description_text(text, title_hint=title_hint)


def save_parsed_job_description(parsed: ParsedJobDescription, output_path: Path) -> None:
    """Save a ParsedJobDescription to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = parsed.model_dump(mode="json")
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")