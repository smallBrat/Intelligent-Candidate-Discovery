from datetime import date

from app.services.normalization import normalize_candidate_record


def test_normalize_candidate_record_handles_missing_and_noisy_fields() -> None:
    raw_candidate = {
        "candidate_id": "CAND_1234567",
        "profile": {
            "anonymized_name": "  Test Candidate  ",
            "headline": "  Senior ML Engineer  ",
            "summary": None,
            "location": "  Bengaluru  ",
            "country": " India ",
            "years_of_experience": "7.5",
            "current_title": "  ML Engineer  ",
            "current_company": "  Example Corp  ",
            "current_company_size": "1001-5000",
            "current_industry": "Internet",
        },
        "career_history": [
            {
                "company": "Example Corp",
                "title": "ML Engineer",
                "start_date": "2023-01-01",
                "end_date": None,
                "duration_months": 24,
                "is_current": True,
                "industry": "Internet",
                "company_size": "1001-5000",
                "description": "Built retrieval systems for production users.",
            }
        ],
        "education": [],
        "skills": [
            {"name": "  Python  ", "proficiency": "advanced", "endorsements": 12, "duration_months": 48},
            {"name": "Python", "proficiency": "expert", "endorsements": 30, "duration_months": 60},
            {"name": None, "proficiency": "beginner", "endorsements": 0, "duration_months": 0},
        ],
        "redrob_signals": {
            "profile_completeness_score": 92,
            "signup_date": "2025-01-01",
            "last_active_date": "2026-05-20",
            "open_to_work_flag": True,
            "profile_views_received_30d": 11,
            "applications_submitted_30d": 2,
            "recruiter_response_rate": 0.8,
            "avg_response_time_hours": 12,
            "skill_assessment_scores": {"Python": 88, "Bad Score": 200},
            "connection_count": 42,
            "endorsements_received": 10,
            "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 20, "max": 30},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": False,
            "github_activity_score": 15,
            "search_appearance_30d": 5,
            "saved_by_recruiters_30d": 2,
            "interview_completion_rate": 0.9,
            "offer_acceptance_rate": 0.5,
            "verified_email": True,
            "verified_phone": False,
            "linkedin_connected": True,
        },
    }

    normalized = normalize_candidate_record(raw_candidate, reference_date=date(2026, 6, 1))

    assert normalized.candidate_id == "CAND_1234567"
    assert normalized.profile.anonymized_name == "Test Candidate"
    assert normalized.profile.years_of_experience == 7.5
    assert len(normalized.skills) == 1
    assert normalized.skills[0].name == "Python"
    assert normalized.skills[0].proficiency_rank == 4
    assert normalized.signals.skill_assessment_scores == {"Python": 88.0}
    assert "Senior ML Engineer" in normalized.text.full_text
    assert "Python" in normalized.text.full_text
    assert normalized.quality.source_record_is_partial is False


def test_normalize_candidate_record_flags_partial_records() -> None:
    normalized = normalize_candidate_record({"candidate_id": "CAND_7654321"}, reference_date=date(2026, 6, 1))

    assert normalized.candidate_id == "CAND_7654321"
    assert normalized.quality.source_record_is_partial is True
    assert "profile.headline" in normalized.quality.missing_fields
    assert normalized.text.full_text == ""
