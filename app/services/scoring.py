from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from app.services.scoring_config import DEFAULT_ELIGIBLE_WEIGHTS, ScoringConfig
from app.services.scoring_eligibility import evaluate_eligibility
from app.services.scoring_types import ScoredCandidate, ranking_sort_key
from app.services.scoring_features import (
    analyze_role,
    calibrate_rerank_score,
    calibrate_retrieval_score,
    compute_critical_skill_fit,
    compute_domain_fit_evidence,
    compute_experience_fit,
    compute_profile_confidence,
    compute_skill_fit,
    derive_skill_buckets,
    detect_contradictions,
)


def validate_weights(weights: Mapping[str, float]) -> None:
    total = sum(weights.values())
    if abs(total - 1.0) > 0.02:
        raise ValueError(f"weights must sum to ~1.0, got {total:.4f}")


# Backward-compatible alias
DEFAULT_WEIGHTS = DEFAULT_ELIGIBLE_WEIGHTS


def _extract_key_evidence_snippets(evidence: Mapping[str, Any], preview: str | None) -> List[str]:
    """Extract 2-3 short, high-signal evidence snippets from candidate text."""
    snippets: List[str] = []
    if not preview:
        return snippets

    # Look for high-signal patterns in the preview text
    import re
    signal_patterns = [
        (r'(?:improved|increased|boosted|raised)\s+.*?NDCG.*?from\s+[\d.]+\s+to\s+[\d.]+', 'NDCG improvement'),
        (r'(?:rebuilt|built|designed|architected|led)\s+.*?(?:pipeline|system|platform|infrastructure)', 'system building'),
        (r'(?:deployed|shipped|production|live)\s+.*?(?:system|pipeline|model|service|platform)', 'production deployment'),
        (r'(?:p95|p99|latency|throughput|QPS|queries?\s+per\s+second).*?(?:\d+\s*ms|\d+\s*req)', 'performance'),
        (r'(?:NDCG|MRR|MAP)\s*(?:@|at)?\s*\d+', 'evaluation metric'),
        (r'(?:FAISS|Pinecone|Weaviate|Qdrant|Milvus|Elasticsearch|OpenSearch)', 'vector DB'),
        (r'(?:fine-tun|LoRA|QLoRA|PEFT|instruction-tun)', 'LLM fine-tuning'),
        (r'(?:learning.to.rank|LTR|XGBoost|ranker|ranking model)', 'ranking model'),
        (r'(?:embedding|vector|dense retrieval|hybrid retrieval|cross.encoder)', 'retrieval'),
        (r'(?:recommendation|search|ranking)\s+(?:system|pipeline|engine|infrastructure)', 'domain system'),
    ]

    preview_lower = preview.lower()
    for pattern, _label in signal_patterns:
        match = re.search(pattern, preview, re.IGNORECASE)
        if match:
            snippet = match.group(0).strip()
            if len(snippet) > 60:
                snippet = snippet[:57] + "..."
            if snippet not in snippets:
                snippets.append(snippet)
            if len(snippets) >= 3:
                break

    # If we still need snippets, pull from domain evidence
    if len(snippets) < 2:
        domain_strong = evidence.get("domain_evidence_strong") or []
        for d in domain_strong[:2]:
            if d not in snippets:
                snippets.append(d)
            if len(snippets) >= 3:
                break

    return snippets[:3]


def _build_risk_flags(
    *,
    eligibility: Any,
    evidence: Mapping[str, Any],
    components: Mapping[str, float],
) -> List[str]:
    """Build a list of recruiter-friendly risk flags."""
    flags: List[str] = []
    missing = evidence.get("critical_skills_missing") or []
    matched = evidence.get("critical_skills_matched") or []
    years = evidence.get("years_of_experience")
    role_level = evidence.get("role_alignment_level", "")
    role_family = evidence.get("role_family", "")

    # Experience risks
    if years is not None:
        if years < 4:
            flags.append("Below target experience range")
        elif years < 5:
            flags.append("Experience at lower end of target range")

    # Skill gaps — only flag meaningful issues
    if len(matched) < 4:
        flags.append("Limited critical skill matches")
    if "Python" in missing:
        flags.append("No explicit Python evidence")
    if "Retrieval" in missing and "Embeddings" in missing:
        flags.append("Missing core retrieval/embeddings signals")
    # Only flag missing eval metrics if candidate has < 6 matched skills
    # (top candidates almost never mention NDCG/MRR/MAP explicitly)
    if "NDCG" in missing and "MRR" in missing and "MAP" in missing and len(matched) < 6:
        flags.append("Missing explicit evaluation metric evidence")
    if "FAISS" in missing and "Vector databases" in missing:
        flags.append("Weak vector DB evidence")

    # Role alignment
    if role_level == "ambiguous":
        flags.append("Role family inferred, not explicit")
    if "inferred" in role_family:
        flags.append("Role family inferred from evidence")

    # Production signal
    domain_strong = evidence.get("domain_evidence_strong") or []
    prod_terms = {"production", "deployed", "shipped", "live", "serving"}
    has_prod = any(t in " ".join(domain_strong).lower() for t in prod_terms)
    if not has_prod and len(domain_strong) < 3:
        flags.append("Limited production deployment signal")

    return flags


def _build_recruiter_explanation(
    *,
    candidate_id: str,
    eligibility: Any,
    components: Mapping[str, float],
    evidence: Mapping[str, Any],
    include_reasons: List[str],
    exclude_reasons: List[str],
    preview: str | None = None,
) -> tuple[str, str, List[str], List[str]]:
    """Build differentiated recruiter explanation, summary, evidence snippets, and risk flags.

    Returns: (recruiter_summary, explanation, key_evidence_snippets, risk_flags)
    """
    status = eligibility.eligibility_status
    role_family = evidence.get("role_family", "unknown role")
    years = evidence.get("years_of_experience")
    years_str = f"{years:.1f} years" if years is not None else "unknown experience"
    matched = evidence.get("critical_skills_matched") or []
    missing = evidence.get("critical_skills_missing") or []
    domain_strong = evidence.get("domain_evidence_strong") or []

    # Extract evidence snippets
    snippets = _extract_key_evidence_snippets(evidence, preview)

    # Build risk flags
    risk_flags = _build_risk_flags(eligibility=eligibility, evidence=evidence, components=components)

    if status == "rejected":
        summary = f"Not recommended: {eligibility.rejection_reason or 'failed eligibility gates'}."
        detail_parts = [
            f"Rejected — {eligibility.rejection_reason}.",
        ]
        if eligibility.eligibility_reasons_failed:
            detail_parts.append(f"Failed checks: {'; '.join(eligibility.eligibility_reasons_failed[:4])}.")
        if missing:
            detail_parts.append(f"Critical gaps: {', '.join(missing[:5])}.")
        detail = " ".join(detail_parts)
        return summary, detail, snippets, risk_flags

    # Build differentiated summary
    # Determine strength tier
    n_matched = len(matched)
    has_snippets = len(snippets) > 0
    n_risk = len(risk_flags)

    if n_matched >= 7 and has_snippets and n_risk <= 1:
        strength = "Strong fit"
    elif n_matched >= 6 and n_risk <= 2:
        strength = "Good fit"
    elif n_matched >= 5:
        strength = "Moderate fit"
    else:
        strength = "Borderline fit"

    # Build summary line
    summary_parts = [f"{strength}: {years_str} as {role_family}"]

    # Add top matching area
    top_skills = matched[:3]
    if top_skills:
        summary_parts.append(f"with {', '.join(top_skills)}")

    # Add key evidence highlight if available
    if snippets:
        summary_parts.append(f". Key evidence: {snippets[0]}")

    summary = " ".join(summary_parts) + "."

    # Build detailed explanation
    detail_parts: List[str] = []

    # Opening with role/experience context
    detail_parts.append(f"{strength}: {years_str} experience as {role_family}.")

    # Matched skills
    if matched:
        detail_parts.append(f"Matched: {', '.join(matched)}.")

    # Missing skills
    if missing:
        detail_parts.append(f"Missing: {', '.join(missing)}.")

    # Evidence snippets
    if snippets:
        detail_parts.append(f"Evidence: {'; '.join(snippets)}.")

    # Domain evidence
    if domain_strong:
        detail_parts.append(f"Domain signals: {', '.join(domain_strong[:4])}.")

    # Preferred skills
    pref_matched = evidence.get("preferred_skills_matched") or []
    if pref_matched:
        detail_parts.append(f"Preferred skills: {', '.join(pref_matched)}.")

    # Risk flags
    if risk_flags:
        detail_parts.append(f"Risks: {'; '.join(risk_flags)}.")

    # Contradiction flags
    contr_flags = evidence.get("contradiction_flags") or []
    if contr_flags:
        detail_parts.append(f"Flags: {'; '.join(contr_flags)}.")

    detail = " ".join(detail_parts)
    return summary, detail, snippets, risk_flags


def score_candidates(
    parsed_job: Mapping[str, Any],
    reranked_rows: Sequence[Mapping[str, Any]],
    candidates_by_id: Mapping[str, Mapping[str, Any]],
    config: ScoringConfig | None = None,
) -> List[ScoredCandidate]:
    cfg = config or ScoringConfig()
    cfg.validate()
    rubric = parsed_job.get("rubric") or {}

    critical_names, regular_must, preferred = derive_skill_buckets(
        rubric.get("must_have_skills") or [],
        rubric.get("preferred_skills") or [],
        cfg,
    )

    all_scored: List[ScoredCandidate] = []

    for row in reranked_rows:
        cid = row["candidate_id"]
        record = candidates_by_id.get(cid, {})
        raw_retrieval = float(row.get("retrieval_score", 0.0))
        raw_rerank = float(row.get("rerank_score", 0.0))

        retrieval_cal = calibrate_retrieval_score(raw_retrieval, cfg)
        rerank_cal = calibrate_rerank_score(raw_rerank, cfg)

        role = analyze_role(record)
        critical = compute_critical_skill_fit(critical_names, record, role)
        regular = compute_skill_fit(regular_must, record, evidence_source="technical") if regular_must else compute_skill_fit([], record)
        must_combined = compute_skill_fit(rubric.get("must_have_skills") or [], record, evidence_source="technical")
        pref = compute_skill_fit(preferred, record, evidence_source="technical")

        profile = record.get("profile") or {}
        years = profile.get("years_of_experience")
        exp_fit = compute_experience_fit(
            float(years) if years is not None else None,
            rubric.get("required_experience_min_years"),
            rubric.get("required_experience_max_years"),
        )

        domain = compute_domain_fit_evidence(rubric.get("domain_preferences") or [], record, cfg)

        eligibility = evaluate_eligibility(
            role=role,
            critical=critical,
            must=must_combined,
            experience_fit=exp_fit,
            config=cfg,
        )

        apply_confidence = eligibility.eligibility_status in ("eligible", "borderline")
        profile_conf, conf_notes = compute_profile_confidence(record, cfg, apply=apply_confidence)
        if eligibility.eligibility_status == "borderline":
            profile_conf = min(profile_conf, cfg.profile_confidence_cap_borderline)

        contradictions = detect_contradictions(
            role=role,
            critical=critical,
            must=must_combined,
            domain=domain,
            retrieval_cal=retrieval_cal,
            rerank_cal=rerank_cal,
            profile_conf=profile_conf,
            raw_retrieval=raw_retrieval,
            raw_rerank=raw_rerank,
            config=cfg,
        )

        components = {
            "retrieval_score": retrieval_cal,
            "rerank_score": rerank_cal,
            "critical_skill_fit": critical.score if critical_names else 1.0,
            "must_have_skill_fit": must_combined.score,
            "preferred_skill_fit": pref.score,
            "experience_fit": exp_fit,
            "domain_fit": domain.domain_fit_score,
            "role_fit": role.role_fit_score,
            "profile_confidence": profile_conf,
            "contradiction_penalty": contradictions.contradiction_penalty,
        }

        include_reasons: List[str] = []
        exclude_reasons: List[str] = list(eligibility.eligibility_reasons_failed)

        weighted = sum(cfg.weights.get(k, 0.0) * components.get(k, 0.0) for k in cfg.weights)
        final = max(0.0, weighted - contradictions.contradiction_penalty)
        if eligibility.eligibility_status == "borderline":
            final = min(final, cfg.borderline_score_cap)
        if role.role_alignment_level == "misaligned_nontechnical":
            final = min(final, 0.08)
        if eligibility.eligibility_status == "rejected":
            final = min(final, 0.12)

        if critical.matched:
            include_reasons.append(f"{len(critical.matched)} critical skills demonstrated")
        if domain.domain_evidence_strong:
            include_reasons.append(domain.domain_fit_reason)
        if role.role_alignment_level == "aligned_technical":
            include_reasons.append("role family aligned")

        evidence: Dict[str, Any] = {
            "critical_skills_matched": critical.matched,
            "critical_skills_missing": critical.missing,
            "regular_must_have_matched": regular.matched,
            "regular_must_have_missing": regular.missing,
            "must_have_skills_matched": must_combined.matched,
            "must_have_skills_missing": must_combined.missing,
            "preferred_skills_matched": pref.matched,
            "preferred_skills_missing": pref.missing,
            "domain_evidence_strong": domain.domain_evidence_strong,
            "domain_evidence_weak": domain.domain_evidence_weak,
            "domain_fit_reason": domain.domain_fit_reason,
            "role_family": role.role_family,
            "role_alignment_level": role.role_alignment_level,
            "role_penalty_applied": role.role_penalty_applied,
            "role_evidence": role.role_evidence,
            "transition_detected": role.transition_detected,
            "contradiction_flags": contradictions.contradiction_flags,
            "contradiction_penalty": contradictions.contradiction_penalty,
            "contradiction_reason": contradictions.contradiction_reason,
            "confidence_notes": conf_notes,
            "years_of_experience": years,
            "raw_retrieval_score": raw_retrieval,
            "raw_rerank_score": raw_rerank,
            "calibrated_retrieval_score": retrieval_cal,
            "calibrated_rerank_score": rerank_cal,
        }

        preview_text = row.get("preview")
        recruiter_summary, explanation, key_snippets, risk_flags = _build_recruiter_explanation(
            candidate_id=cid,
            eligibility=eligibility,
            components=components,
            evidence=evidence,
            include_reasons=include_reasons,
            exclude_reasons=exclude_reasons,
            preview=preview_text,
        )

        # Add new fields to evidence for output
        evidence["key_evidence_snippets"] = key_snippets
        evidence["risk_flags"] = risk_flags

        # Promote top-level recruiter-facing fields
        profile = record.get("profile") or {}
        evidence["current_title"] = profile.get("current_title")
        evidence["current_company"] = profile.get("current_company")
        evidence["location"] = profile.get("location")
        evidence["willing_to_relocate"] = record.get("signals", {}).get("willing_to_relocate")
        evidence["notice_period_days"] = record.get("signals", {}).get("notice_period_days")
        evidence["recruiter_response_rate"] = record.get("signals", {}).get("recruiter_response_rate")

        all_scored.append(
            ScoredCandidate(
                candidate_id=cid,
                rank=0,
                final_score=final,
                components=components,
                evidence=evidence,
                explanation=explanation,
                recruiter_summary=recruiter_summary,
                eligibility=eligibility,
                preview=preview_text,
                retrieval_rank=row.get("retrieval_rank"),
                rerank_rank=row.get("rerank_rank"),
            )
        )

    all_scored.sort(key=ranking_sort_key)
    return all_scored


def score_and_select_shortlist(
    parsed_job: Mapping[str, Any],
    reranked_rows: Sequence[Mapping[str, Any]],
    candidates_by_id: Mapping[str, Mapping[str, Any]],
    config: ScoringConfig | None = None,
) -> tuple[List[ScoredCandidate], Dict[str, int]]:
    """Score all candidates in the pool, then select top-N shortlist."""
    cfg = config or ScoringConfig()
    cfg.validate()
    from app.services.shortlist import select_shortlist

    all_scored = score_candidates(parsed_job, reranked_rows, candidates_by_id, config=cfg)
    return select_shortlist(all_scored, cfg)


def score_candidates_for_output(
    parsed_job: Mapping[str, Any],
    reranked_rows: Sequence[Mapping[str, Any]],
    candidates_by_id: Mapping[str, Mapping[str, Any]],
    config: ScoringConfig | None = None,
) -> List[ScoredCandidate]:
    """Backward-compatible: return shortlist selection (not all scored rows)."""
    from app.services.shortlist import select_shortlist

    all_scored = score_candidates(parsed_job, reranked_rows, candidates_by_id, config=config or ScoringConfig())
    selected, _ = select_shortlist(all_scored, config or ScoringConfig())
    if config and config.include_rejected_in_output:
        all_scored = score_candidates(parsed_job, reranked_rows, candidates_by_id, config=config)
        return all_scored
    return selected


# Legacy helpers re-exported for tests
def compute_role_fit(record: Mapping[str, Any]) -> tuple[float, List[str]]:
    role = analyze_role(record)
    return role.role_fit_score, role.role_evidence


def compute_domain_fit(domain_preferences: Sequence[str], record: Mapping[str, Any]) -> tuple[float, List[str]]:
    domain = compute_domain_fit_evidence(domain_preferences, record, ScoringConfig())
    matched = domain.domain_evidence_strong + domain.domain_evidence_weak
    return domain.domain_fit_score, matched


def normalize_minmax(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi - lo < 1e-9:
        return [0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]
