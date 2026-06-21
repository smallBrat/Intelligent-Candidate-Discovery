"""Behavioral fit scorer for the Redrob Senior AI Engineer JD.

Scores candidates on platform activity, recruiter responsiveness,
availability, and location fit.  These signals determine whether a
perfect-on-paper candidate is actually reachable and available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from app.ranking.candidate_evidence import CandidateEvidence
from app.ranking.config import RankingConfig
from app.ranking.jd_rubric import JDRubric


@dataclass
class BehavioralScore:
    score: float
    availability_score: float
    response_score: float
    location_score: float
    notes: List[str] = field(default_factory=list)


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, v))


def score_behavioral_fit(evidence: CandidateEvidence, jd: JDRubric, config: RankingConfig) -> BehavioralScore:
    notes: List[str] = []

    # --- Activity / recency ---
    # JD says: "a perfect-on-paper candidate who hasn't logged in for 6 months
    # and has a 5% recruiter response rate is, for hiring purposes, not actually
    # available. Down-weight them appropriately."
    availability = evidence.recent_coding_signal
    if evidence.days_since_active is not None:
        if evidence.days_since_active <= 30:
            notes.append("Active on platform (<=30d)")
        elif evidence.days_since_active > 180:
            availability *= 0.5
            notes.append(f"Inactive ~{evidence.days_since_active}d")

    # --- Recruiter response likelihood ---
    response = 0.5
    if evidence.recruiter_response_rate is not None:
        response = _clip01(float(evidence.recruiter_response_rate))
        if response < 0.15:
            notes.append(f"Low recruiter response ({response:.0%})")
        elif response >= 0.4:
            notes.append(f"Strong response rate ({response:.0%})")

    # --- Location fit / willingness to relocate ---
    # JD says: "Pune/Noida-preferred but flexible. Candidates in Hyderabad,
    # Pune, Mumbai, Delhi NCR welcome to apply."
    location = 0.6
    loc_blob = (evidence.location or "").lower()
    preferred = [x.lower() for x in jd.location_constraints]
    if any(p in loc_blob for p in preferred if len(p) > 3):
        location = 0.95
        notes.append("Location matches JD preferences")
    elif evidence.willing_to_relocate:
        location = 0.85
        notes.append("Willing to relocate")

    # --- Notice period ---
    # JD says: "We'd love sub-30-day notice. We can buy out up to 30 days."
    notice = 0.7
    pref_notice = jd.notice_period_constraints.get("preferred_notice_days", 30)
    if evidence.notice_period_days is not None:
        nd = int(evidence.notice_period_days)
        if nd <= pref_notice:
            notice = 1.0
            notes.append(f"Notice period {nd}d (favorable)")
        elif nd <= pref_notice + 30:
            notice = 0.75
        else:
            notice = 0.45
            notes.append(f"Long notice period {nd}d")

    # --- Profile completeness and open-to-work flag ---
    completeness = _clip01(evidence.profile_completeness / 100.0)
    otw = 0.1 if evidence.open_to_work else 0.0

    composite = _clip01(
        0.35 * availability + 0.25 * response + 0.2 * location + 0.15 * notice + 0.05 * completeness + otw
    )

    return BehavioralScore(
        score=composite,
        availability_score=availability,
        response_score=response,
        location_score=location,
        notes=notes,
    )
