from __future__ import annotations

import json
from pathlib import Path

from app.services.scoring import score_candidates
from app.services.scoring_config import ScoringConfig
from app.services.shortlist import passes_hard_filter, select_shortlist
from app.services.scoring_features import (
    analyze_role,
    calibrate_rerank_score,
    compute_domain_fit_evidence,
    compute_skill_fit,
    detect_contradictions,
    derive_skill_buckets,
)
from app.services.scoring_eligibility import evaluate_eligibility


def _job_rubric():
    return {
        "rubric": {
            "job_title": "Senior AI Engineer",
            "must_have_skills": [
                "Embeddings",
                "Retrieval",
                "Ranking",
                "Vector databases",
                "FAISS",
                "Python",
                "Evaluation frameworks",
                "NDCG",
                "MRR",
                "MAP",
            ],
            "preferred_skills": ["LoRA"],
            "required_experience_min_years": 5.0,
            "required_experience_max_years": 9.0,
            "domain_preferences": ["search", "ranking", "recommendation"],
        }
    }


def _strong_candidate(cid: str = "C_GOOD") -> dict:
    return {
        "candidate_id": cid,
        "profile": {
            "years_of_experience": 6.0,
            "current_title": "Recommendation Systems Engineer",
            "headline": "Search, Ranking & Retrieval",
            "summary": "Built embedding-based retrieval and ranking in production with Python, FAISS, NDCG evaluation.",
        },
        "skills": [
            {"name": "Python"},
            {"name": "FAISS"},
            {"name": "Embeddings"},
            {"name": "Retrieval"},
        ],
        "career_history": [
            {"title": "ML Engineer", "description": "Shipped hybrid retrieval and learning-to-rank models"}
        ],
        "text": {
            "full_text": "embedding retrieval ranking faiss python ndcg mrr recommendation system production",
            "skills_text": "Python; FAISS; Embeddings; Retrieval",
            "career_text": "recommendation systems retrieval",
        },
        "signals": {
            "profile_completeness_score": 88,
            "recruiter_response_rate": 0.4,
            "days_since_last_active": 12,
        },
    }


def _marketing_false_positive(cid: str = "C_BAD") -> dict:
    return {
        "candidate_id": cid,
        "profile": {
            "years_of_experience": 6.0,
            "current_title": "Marketing Manager",
            "headline": "Marketing Manager | search ranking recommendation talent intelligence",
            "summary": "Curious about ChatGPT for content and recruiting marketplace growth campaigns.",
        },
        "skills": [{"name": "Marketing"}, {"name": "SEO"}],
        "text": {
            "full_text": "marketing manager chatgpt search ranking recommendation recruiting talent intelligence marketplace",
            "career_text": "marketing manager brand campaigns",
        },
        "signals": {
            "profile_completeness_score": 92,
            "recruiter_response_rate": 0.5,
            "days_since_last_active": 5,
            "open_to_work_flag": True,
        },
    }


def _adjacent_candidate(cid: str = "C_ADJ") -> dict:
    return {
        "candidate_id": cid,
        "profile": {
            "years_of_experience": 5.5,
            "current_title": "Software Engineer",
            "headline": "Backend engineer exploring retrieval systems",
            "summary": "Built APIs and experimented with embeddings and vector search in side projects.",
        },
        "skills": [{"name": "Python"}, {"name": "FAISS"}],
        "text": {
            "full_text": "software engineer python faiss embedding retrieval side project",
            "career_text": "backend engineer python",
        },
        "signals": {"profile_completeness_score": 75, "days_since_last_active": 20},
    }


def test_strong_candidate_eligible_and_ranks_high():
    cfg = ScoringConfig()
    good = _strong_candidate()
    bad = _marketing_false_positive()
    reranked = [
        {"candidate_id": "C_BAD", "retrieval_rank": 1, "retrieval_score": 0.66, "rerank_score": -0.5, "rerank_rank": 1},
        {"candidate_id": "C_GOOD", "retrieval_rank": 2, "retrieval_score": 0.64, "rerank_score": -1.0, "rerank_rank": 2},
    ]
    all_scored = score_candidates(_job_rubric(), reranked, {"C_GOOD": good, "C_BAD": bad}, config=cfg)
    selected, _ = select_shortlist(all_scored, cfg)
    assert selected[0].candidate_id == "C_GOOD"
    assert selected[0].eligibility.eligibility_status == "eligible"
    assert selected[0].final_score > 0.5
    bad_row = next(c for c in all_scored if c.candidate_id == "C_BAD")
    assert not passes_hard_filter(bad_row, cfg)


def test_marketing_false_positive_rejected():
    from app.services.scoring_features import compute_critical_skill_fit

    cfg = ScoringConfig()
    bad = _marketing_false_positive()
    rubric = _job_rubric()
    critical, _, _ = derive_skill_buckets(rubric["rubric"]["must_have_skills"], [], cfg)
    role = analyze_role(bad)
    crit = compute_critical_skill_fit(critical, bad, role)
    elig = evaluate_eligibility(
        role=role,
        critical=crit,
        must=compute_skill_fit(rubric["rubric"]["must_have_skills"], bad),
        experience_fit=1.0,
        config=cfg,
    )
    assert elig.eligibility_status == "rejected"
    domain = compute_domain_fit_evidence(rubric["rubric"]["domain_preferences"], bad, cfg)
    assert domain.domain_fit_score <= 0.25


def test_adjacent_technical_borderline_not_rejected():
    cfg = ScoringConfig()
    adj = _adjacent_candidate()
    rubric = _job_rubric()
    critical, _, _ = derive_skill_buckets(rubric["rubric"]["must_have_skills"], [], cfg)
    crit = compute_skill_fit(critical, adj)
    role = analyze_role(adj)
    elig = evaluate_eligibility(
        role=role,
        critical=crit,
        must=compute_skill_fit(rubric["rubric"]["must_have_skills"], adj),
        experience_fit=1.0,
        config=cfg,
    )
    assert elig.eligibility_status in ("borderline", "eligible")
    assert role.role_alignment_level == "adjacent_technical"


def test_complete_irrelevant_profile_not_high_rank():
    cfg = ScoringConfig()
    bad = _marketing_false_positive()
    good = _strong_candidate()
    reranked = [
        {"candidate_id": "C_BAD", "retrieval_rank": 1, "retrieval_score": 0.66, "rerank_score": -0.2, "rerank_rank": 1},
        {"candidate_id": "C_GOOD", "retrieval_rank": 2, "retrieval_score": 0.60, "rerank_score": -1.5, "rerank_rank": 2},
    ]
    all_scored = score_candidates(_job_rubric(), reranked, {"C_GOOD": good, "C_BAD": bad}, config=cfg)
    selected, _ = select_shortlist(all_scored, cfg)
    assert selected[0].candidate_id == "C_GOOD"
    assert selected[0].final_score > 0.4


def test_contradiction_high_retrieval_zero_critical():
    from app.services.scoring_features import compute_critical_skill_fit

    cfg = ScoringConfig()
    bad = _marketing_false_positive()
    rubric = _job_rubric()
    critical, _, _ = derive_skill_buckets(rubric["rubric"]["must_have_skills"], [], cfg)
    role = analyze_role(bad)
    crit = compute_critical_skill_fit(critical, bad, role)
    must = compute_skill_fit(rubric["rubric"]["must_have_skills"], bad)
    role = analyze_role(bad)
    domain = compute_domain_fit_evidence(rubric["rubric"]["domain_preferences"], bad, cfg)
    c = detect_contradictions(
        role=role,
        critical=crit,
        must=must,
        domain=domain,
        retrieval_cal=0.8,
        rerank_cal=0.5,
        profile_conf=0.9,
        raw_retrieval=0.65,
        raw_rerank=-0.2,
        config=cfg,
    )
    assert c.contradiction_penalty > 0
    assert len(c.contradiction_flags) >= 1


def test_domain_keyword_trap_low_domain_fit():
    cfg = ScoringConfig()
    bad = _marketing_false_positive()
    domain = compute_domain_fit_evidence(_job_rubric()["rubric"]["domain_preferences"], bad, cfg)
    assert domain.domain_fit_score < 0.3


def test_borderline_score_cap():
    cfg = ScoringConfig()
    cfg.borderline_score_cap = 0.45
    good = _strong_candidate("C_GOOD")
    adj = _adjacent_candidate("C_ADJ")
    reranked = [
        {"candidate_id": "C_GOOD", "retrieval_rank": 1, "retrieval_score": 0.66, "rerank_score": -0.1, "rerank_rank": 1},
        {"candidate_id": "C_ADJ", "retrieval_rank": 2, "retrieval_score": 0.62, "rerank_score": -5.0, "rerank_rank": 2},
    ]
    all_scored = score_candidates(_job_rubric(), reranked, {"C_GOOD": good, "C_ADJ": adj}, config=cfg)
    selected, _ = select_shortlist(all_scored, cfg)
    eligible = [r for r in selected if r.eligibility.eligibility_status == "eligible"]
    borderline = [r for r in selected if r.eligibility.eligibility_status == "borderline"]
    if eligible and borderline:
        assert eligible[0].final_score > borderline[0].final_score
        assert borderline[0].final_score <= cfg.borderline_score_cap + 0.01


def test_rejected_excluded_by_default():
    cfg = ScoringConfig()
    cfg.include_rejected_in_output = False
    bad = _marketing_false_positive()
    good = _strong_candidate()
    reranked = [
        {"candidate_id": "C_BAD", "retrieval_rank": 1, "retrieval_score": 0.66, "rerank_score": -0.1, "rerank_rank": 1},
        {"candidate_id": "C_GOOD", "retrieval_rank": 2, "retrieval_score": 0.60, "rerank_score": -1.0, "rerank_rank": 2},
    ]
    all_scored = score_candidates(_job_rubric(), reranked, {"C_GOOD": good, "C_BAD": bad}, config=cfg)
    selected, stats = select_shortlist(all_scored, cfg)
    ids = [r.candidate_id for r in selected]
    assert "C_BAD" not in ids
    assert not passes_hard_filter(next(c for c in all_scored if c.candidate_id == "C_BAD"), cfg)
    assert stats["selected"] >= 1


def test_rerank_calibration_preserves_gap():
    cfg = ScoringConfig()
    strong = calibrate_rerank_score(-0.12, cfg)
    weak = calibrate_rerank_score(-6.0, cfg)
    assert strong > 0.8
    assert weak < 0.2


def test_build_shortlist_pipeline(tmp_path: Path):
    from pipelines.score_candidates import build_shortlist

    parsed_path = tmp_path / "job.json"
    parsed_path.write_text(json.dumps(_job_rubric()), encoding="utf-8")
    cand_path = tmp_path / "cands.jsonl"
    cand_path.write_text(json.dumps(_strong_candidate("C1")) + "\n", encoding="utf-8")
    reranked = [{"candidate_id": "C1", "retrieval_rank": 1, "retrieval_score": 0.65, "rerank_score": -0.1, "rerank_rank": 1}]
    out = build_shortlist(parsed_path, cand_path, reranked)
    assert out[0]["candidate_id"] == "C1"
    assert "eligibility_status" in out[0]
    assert "recruiter_summary" in out[0]
