from __future__ import annotations

import csv
import json
from pathlib import Path

from app.ranking.candidate_evidence import parse_candidate_evidence
from app.ranking.composite import rank_single_candidate
from app.ranking.config import RankingConfig
from app.ranking.hard_negatives import evaluate_hard_negatives
from app.ranking.jd_rubric import build_jd_rubric
from app.ranking.pipeline import RankingPipeline, select_shortlist


def _jd():
    text = Path("data/processed/job_rubric.json").read_text(encoding="utf-8")
    return build_jd_rubric(json.loads(text)["raw"]["source_text"])


def _ml_candidate():
    return {
        "candidate_id": "C_ML",
        "profile": {
            "years_of_experience": 6.0,
            "current_title": "Recommendation Systems Engineer",
            "headline": "Search Ranking Retrieval",
            "summary": "Shipped embedding-based retrieval and ranking in production. Python, FAISS, NDCG benchmarks.",
            "location": "Pune, India",
        },
        "skills": [{"name": "Python"}, {"name": "FAISS"}],
        "career_history": [
            {"title": "ML Engineer", "description": "deployed retrieval system to users", "company": "Acme AI", "industry": "SaaS", "duration_months": 36}
        ],
        "text": {"full_text": "production deployment retrieval ranking embedding faiss python ndcg"},
        "signals": {"profile_completeness_score": 85, "recruiter_response_rate": 0.5, "days_since_last_active": 10, "open_to_work_flag": True},
    }


def _marketing_candidate():
    return {
        "candidate_id": "C_MKT",
        "profile": {
            "years_of_experience": 6.0,
            "current_title": "Marketing Manager",
            "headline": "Marketing | search ranking keywords",
            "summary": "ChatGPT for content. Marketing campaigns.",
        },
        "skills": [{"name": "Marketing"}],
        "text": {"full_text": "marketing manager chatgpt search ranking"},
        "signals": {"profile_completeness_score": 90, "recruiter_response_rate": 0.6, "days_since_last_active": 5},
    }


def test_marketing_hard_rejected():
    jd = _jd()
    cfg = RankingConfig()
    ev = parse_candidate_evidence(_marketing_candidate())
    hard = evaluate_hard_negatives(ev, jd, cfg)
    assert hard.hard_reject


def test_self_learner_not_shortlisted():
    jd = _jd()
    cfg = RankingConfig()
    record = {
        "candidate_id": "C_SWE",
        "profile": {
            "years_of_experience": 5.0,
            "current_title": "Software Engineer",
            "summary": "RAG side project but haven't done it in a professional capacity yet.",
            "location": "Pune, India",
        },
        "skills": [{"name": "Python"}],
        "text": {"full_text": "python backend rag openai api"},
        "signals": {"recruiter_response_rate": 0.5, "days_since_last_active": 10},
    }
    ev = parse_candidate_evidence(record)
    ranked = rank_single_candidate(ev, jd, cfg)
    assert ranked.tier == "reject" or ranked.final_score < cfg.min_final_score_for_shortlist


def test_pipeline_not_single_candidate():
    jd = _jd()
    cfg = RankingConfig()
    cfg.shortlist_limit = 100
    cfg.min_final_score_for_shortlist = 0.35
    pipeline = RankingPipeline(cfg)
    records = {_ml_candidate()["candidate_id"]: _ml_candidate(), _marketing_candidate()["candidate_id"]: _marketing_candidate()}
    result = pipeline.rank_pool(jd, records, {"C_ML": 0.7, "C_MKT": 0.65}, {"C_ML": -0.1, "C_MKT": -5.0})
    assert len(result.selected) >= 1
    assert result.selected[0].candidate_id == "C_ML"
    assert all(c.candidate_id != "C_MKT" for c in result.selected)


def test_submission_columns_match_sample():
    sample_cols = next(csv.reader(open("sample_submission.csv", encoding="utf-8")))
    assert sample_cols == ["candidate_id", "rank", "score", "reasoning"]
