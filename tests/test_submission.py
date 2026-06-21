from __future__ import annotations

import csv
from pathlib import Path

from app.services.shortlist import SUBMISSION_COLUMNS


def test_submission_csv_schema_matches_sample():
    sample = Path("sample_submission.csv")
    submission = Path("data/output/submission.csv")
    assert sample.exists()
    assert submission.exists()
    with sample.open(encoding="utf-8", newline="") as fh:
        sample_cols = next(csv.reader(fh))
    with submission.open(encoding="utf-8", newline="") as fh:
        out_cols = next(csv.reader(fh))
    assert sample_cols == out_cols == list(SUBMISSION_COLUMNS)
    with submission.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 1
    assert rows[0]["rank"] == "1"
    ranks = [int(r["rank"]) for r in rows]
    assert ranks == list(range(1, len(rows) + 1))
