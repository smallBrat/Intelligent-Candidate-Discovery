"""Generate submission.csv in the exact format required by the organizer.

Reads from data/output/shortlist.json (source of truth) and writes:
  candidate_id, rank, score, reasoning

Mapping:
  candidate_id  -> from shortlist.json
  rank          -> from shortlist.json (1..N)
  score         -> final_score formatted to 4 decimal places
  reasoning     -> concise recruiter-friendly sentence
"""
import csv
import json
from pathlib import Path

SHORTLIST_JSON = Path("data/output/shortlist.json")
OUTPUT_CSV = Path("data/output/submission.csv")

# ── Read shortlist ──
with open(SHORTLIST_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

cands = data.get("candidates", [])
print(f"Read {len(cands)} candidates from {SHORTLIST_JSON}")

# ── Build submission rows ──
rows = []
for c in cands:
    cid = c.get("candidate_id", "")
    rank = c.get("rank", 0)
    score = c.get("final_score", 0.0)
    ev = c.get("evidence", {})

    # Role / title
    title = c.get("current_title") or ev.get("role_family") or "Candidate"

    # Years of experience
    years = c.get("years_of_experience")
    years_str = f"{years:.1f}" if years is not None else "?"

    # Matched skills — name top 2 explicitly for JD relevance
    matched = ev.get("must_have_skills_matched") or []
    n_matched = len(matched)
    top_skills = matched[:2]
    skills_str = ", ".join(top_skills) if top_skills else "core skills"

    # Response rate
    resp_rate = c.get("recruiter_response_rate")

    # Risk flags for bottom-third candidates
    risks = c.get("risk_flags", [])

    # Build concise reasoning: "{title} with {years} yrs; {N} core skills including {top2}; response rate {rate}."
    parts = [f"{title} with {years_str} yrs"]
    parts.append(f"{n_matched} core skills including {skills_str}")
    if resp_rate is not None:
        parts.append(f"response rate {float(resp_rate):.2f}")
    reasoning = "; ".join(parts) + "."

    # For bottom-third candidates, append a brief gap note
    if rank > 67 and risks:
        priority = ["Below target experience range", "No explicit Python evidence",
                     "Missing explicit evaluation metric evidence", "Weak vector DB evidence",
                     "Limited production deployment signal"]
        for p in risks:
            if p in priority:
                reasoning = reasoning[:-1] + f"; {p.lower()}."
                break

    rows.append({
        "candidate_id": cid,
        "rank": rank,
        "score": f"{score:.4f}",
        "reasoning": reasoning,
    })

# ── Sort by rank ascending ──
rows.sort(key=lambda r: r["rank"])

# ── Write CSV ──
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

print(f"Wrote {len(rows)} rows to {OUTPUT_CSV}")

# ── Validate ──
print("\n=== Validation ===")

# Check header
with open(OUTPUT_CSV, "r", encoding="utf-8") as f:
    header = f.readline().strip()
expected_header = "candidate_id,rank,score,reasoning"
assert header == expected_header, f"Header mismatch: '{header}' != '{expected_header}'"
print(f"  Header: OK ({header})")

# Check rows
with open(OUTPUT_CSV, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    read_rows = list(reader)

assert len(read_rows) == len(rows), f"Row count mismatch: {len(read_rows)} != {len(rows)}"
print(f"  Row count: OK ({len(read_rows)})")

# Check rank starts at 1 and increases by 1
for i, row in enumerate(read_rows, start=1):
    assert int(row["rank"]) == i, f"Rank mismatch at row {i}: {row['rank']} != {i}"
print(f"  Rank sequence: OK (1..{len(read_rows)})")

# Check score format (4 decimal places)
for row in read_rows:
    score_str = row["score"]
    assert "." in score_str, f"Score missing decimal: {score_str}"
    decimal_part = score_str.split(".")[1]
    assert len(decimal_part) == 4, f"Score not 4 decimals: {score_str}"
print(f"  Score format: OK (4 decimal places)")

# Check reasoning is non-empty
for row in read_rows:
    assert row["reasoning"].strip(), f"Empty reasoning for {row['candidate_id']}"
print(f"  Reasoning non-empty: OK")

# Check variation
unique = len(set(r["reasoning"] for r in read_rows))
print(f"  Unique reasonings: {unique}/100")

# ── Preview ──
print(f"\n=== First 5 rows ===")
for row in read_rows[:5]:
    print(f"  {row['candidate_id']}, {row['rank']}, {row['score']}, {row['reasoning']}")

print(f"\n=== Rows 50-52 ===")
for row in read_rows[49:52]:
    print(f"  {row['candidate_id']}, {row['rank']}, {row['score']}, {row['reasoning']}")

print(f"\n=== Last 3 rows ===")
for row in read_rows[-3:]:
    print(f"  {row['candidate_id']}, {row['rank']}, {row['score']}, {row['reasoning']}")

print(f"\nDone. Submission file ready at {OUTPUT_CSV}")
