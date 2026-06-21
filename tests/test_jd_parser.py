from pathlib import Path

from app.services.jd_parser import parse_job_description_file


def test_parse_job_description_extracts_core_rubric_fields() -> None:
    parsed = parse_job_description_file(Path("job_description.md"))

    assert parsed.rubric.job_title == "Senior AI Engineer — Founding Team"
    assert parsed.rubric.role_family == "AI Engineering"
    assert parsed.rubric.seniority == "Senior"
    assert parsed.rubric.required_experience_min_years == 5.0
    assert parsed.rubric.required_experience_max_years == 9.0
    assert "Python" in parsed.rubric.must_have_skills
    assert "embeddings" in [skill.lower() for skill in parsed.rubric.must_have_skills]
    assert "Pune" in parsed.rubric.location_constraints.preferred_locations
    assert parsed.rubric.location_constraints.remote_allowed is False
    assert parsed.evidence.title_line is not None


def test_parse_job_description_tracks_behavior_and_compensation_signals() -> None:
    parsed = parse_job_description_file(Path("job_description.md"))

    behavior_blob = " ".join(parsed.rubric.behavioral_traits).lower()
    assert "scrappy" in behavior_blob or "ship" in behavior_blob
    assert parsed.rubric.compensation_constraints.currency == "INR"
    assert parsed.rubric.parsing_notes
