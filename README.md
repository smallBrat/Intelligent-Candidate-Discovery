# Intelligent Candidate Discovery & Ranking

An AI-powered candidate ranking system that takes a job description and a pool of 100,000 candidates, then produces a ranked shortlist of the best 100 fits — with evidence-backed, recruiter-friendly reasoning for every rank.

This system was built for the **Redrob AI Hackathon** (Intelligent Candidate Discovery & Ranking Challenge). It is designed to run entirely on CPU within a 5-minute window, with no external API calls during ranking, and produces a submission-ready CSV that matches the organizer's exact schema.

---

## Problem Statement

### The hiring problem

Recruiters at AI-native companies face a fundamental matching problem: given a nuanced job description (e.g., "Senior AI Engineer — Founding Team") and a pool of 100,000+ candidate profiles, find the 100 candidates who genuinely fit the role — not just those whose profiles contain the most AI keywords.

### Why keyword matching fails

The JD explicitly warns participants:

> *"The 'right answer' to this JD is not 'find candidates whose skills section contains the most AI keywords.' That's a trap we've explicitly built into the dataset."*

Keyword matching fails because:
- **A Tier-5 candidate may not use the words "RAG" or "Pinecone"** — but their career history shows they built a recommendation system at a product company. They're a fit.
- **A candidate who has all the AI keywords listed as skills** but whose title is "Marketing Manager" is not a fit, no matter how perfect their skill list looks.
- **The JD asks for reasoning about production systems, evaluation frameworks, and shipping velocity** — none of which are captured by keyword overlap.

### What matters instead

The right approach reasons about the **gap between what the JD says and what the JD means**. It needs to understand that "5-9 years experience in applied ML at product companies" means something different than "5-9 years in any role with Python listed." It needs to detect hard negatives (pure research, consulting-only, tutorial-only AI) while still recognizing strong candidates who use different vocabulary.

---

## Solution Overview

This system uses a **hybrid retrieve → rerank → evidence-score** pipeline:

1. **Understand the JD** — parse the free-text job description into a structured rubric (must-have skills, disqualifiers, evaluation priorities, location constraints)
2. **Understand each candidate** — normalize raw profiles into structured evidence (years of experience, production ML evidence, embedding/retrieval evidence, Python strength, company types, hard-negative signals)
3. **Retrieve** — use FAISS semantic search over 100K candidate embeddings to find the top 500 most relevant candidates
4. **Rerank** — score each candidate-JD pair with a cross-encoder reranker
5. **Evidence scoring** — apply a multi-dimensional scoring rubric that rewards production deployment evidence, penalizes hard negatives, and generates differentiated reasoning
6. **Shortlist** — select the best 100 candidates with consecutive ranks 1-100
7. **Submit** — export in the organizer's exact CSV format with concise, evidence-backed reasoning

The entire ranking pipeline runs in **~2.6 minutes on CPU** with **~1 GB peak memory**.

---

## Key Features

- **JD-aware rubric builder** — converts free-text job descriptions into structured evaluation criteria (must-have skills, nice-to-haves, disqualifiers, behavioral signals, location constraints, experience bands)
- **Candidate evidence parser** — extracts 30+ signals from raw profiles: total years, current title/company, production ML evidence, embedding/retrieval evidence, Python strength, evaluation framework experience, learning-to-rank experience, LLM fine-tuning, product-company vs consulting history, research-only signals, CV-only signals, coding recency, platform activity, location, notice period, recruiter responsiveness
- **Hard-negative detection** — 9 explicit disqualifier rules (pure research, consulting-only, LangChain/tutorial-only, CV-only, no recent coding, non-technical primary role, title-chaser, closed-source-only, extreme notice period)
- **Semantic retrieval** — FAISS inner-product search over normalized embeddings from `all-MiniLM-L6-v2`
- **Cross-encoder reranking** — `cross-encoder/ms-marco-MiniLM-L-6-v2` for precise JD-candidate relevance scoring
- **Multi-dimensional evidence scoring** — 9 weighted sub-scores: critical skill fit, must-have skill fit, preferred skill fit, role fit, experience fit, domain fit, rerank score, retrieval score, profile confidence
- **Differentiated recruiter reasoning** — each candidate gets a unique, evidence-backed explanation that references their specific skills, experience, evidence highlights, and risks
- **Compact submission format** — converts internal detailed outputs into the organizer's exact 4-column schema
- **Full audit trail** — `shortlist.json` contains every sub-score, evidence snippet, risk flag, and explanation for each of the 100 ranked candidates

---

## Architecture / Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INPUTS                                      │
│  candidates.jsonl (100K profiles)  job_description.md (free text)   │
└────────────────────┬───────────────────────┬────────────────────────┘
                     │                       │
                     ▼                       ▼
┌─────────────────────────┐   ┌─────────────────────────────────────┐
│  1. NORMALIZATION       │   │  2. JD PARSING                      │
│  process_candidates.py  │   │  parse_job_description.py          │
│                         │   │                                     │
│  Raw JSONL → structured │   │  Free text → JDRubric               │
│  normalized JSONL       │   │  (must_haves, disqualifiers,        │
│  + redrob_signals       │   │   priorities, locations, exp band)  │
└────────────┬────────────┘   └──────────────┬──────────────────────┘
             │                               │
             ▼                               │
┌─────────────────────────┐                  │
│  3. EMBEDDING + INDEX   │                  │
│  build_candidate_index  │                  │
│                         │                  │
│  Embed all 100K texts   │                  │
│  → FAISS IP index       │                  │
│  → metadata JSON        │                  │
└────────────┬────────────┘                  │
             │                               │
             ▼                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  4. RETRIEVAL                                                      │
│  retrieve_candidates.py                                            │
│                                                                     │
│  Embed JD query → FAISS search → top-500 candidates                │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  5. RERANKING                                                      │
│  rerank_candidates.py                                              │
│                                                                     │
│  Cross-encoder scores each (JD, candidate_text) pair               │
│  → calibrated rerank_score                                         │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  6. EVIDENCE SCORING                                               │
│  score_candidates.py                                               │
│                                                                     │
│  For each of 500 candidates:                                        │
│    • Parse candidate evidence (30+ signals)                         │
│    • Evaluate hard negatives (9 rules)                              │
│    • Score semantic fit (7 dimensions)                              │
│    • Score behavioral fit (availability, location, notice)          │
│    • Compute weighted composite → final_score                       │
│    • Generate differentiated explanation + snippets + risk flags     │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  7. SHORTLIST SELECTION                                            │
│  app/services/shortlist.py                                         │
│                                                                     │
│  Filter: !hard_reject, tier ∈ {eligible, borderline}                │
│  Sort: eligible first by score, then borderline                    │
│  Select: top 100 with consecutive ranks 1-100                       │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  8. SUBMISSION EXPORT                                              │
│  generate_submission.py                                            │
│                                                                     │
│  shortlist.json → submission.csv                                    │
│  Format: candidate_id, rank, score (4dp), reasoning                 │
│  Reasoning: "{title} with {years} yrs; {N} core skills including    │
│             {top2}; response rate {rate}."                          │
│  + gap notes for bottom-third candidates                            │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Repository Structure

```
├── app/                          # Core application code
│   ├── api/                      # FastAPI endpoints (health check)
│   ├── core/                     # App config, logging, settings
│   ├── models/                   # Pydantic models (Candidate, Job)
│   ├── ranking/                  # JD-aware ranking engine
│   │   ├── jd_rubric.py          # JD → structured rubric builder
│   │   ├── candidate_evidence.py # Profile → structured evidence parser
│   │   ├── hard_negatives.py     # 9 hard-disqualifier rules
│   │   ├── semantic_scorer.py    # 7-dimension semantic fit scoring
│   │   ├── behavioral_scorer.py  # Availability/location/notice scoring
│   │   ├── composite.py          # Weighted composite + tier classification
│   │   ├── pipeline.py           # Orchestration (load → parse → score → select)
│   │   ├── config.py             # RankingConfig dataclass + file loader
│   │   └── export.py             # CSV writer for submission format
│   ├── services/                 # ML services
│   │   ├── jd_parser.py          # Free-text JD → structured rubric (full pipeline)
│   │   ├── normalization.py      # Raw profile → normalized profile
│   │   ├── embeddings.py         # SentenceTransformer embedder
│   │   ├── indexer.py            # FAISS index build/load/search
│   │   ├── reranker.py           # Cross-encoder reranker
│   │   ├── scoring.py            # Multi-dimensional evidence scoring
│   │   ├── scoring_config.py     # ScoringConfig (weights, thresholds)
│   │   ├── scoring_eligibility.py # Eligibility tier classification
│   │   ├── scoring_features.py   # Feature extraction (skills, role, domain, etc.)
│   │   ├── scoring_types.py      # ScoredCandidate dataclass + to_dict()
│   │   └── shortlist.py          # Shortlist selection + reasoning generation
│   └── utils/                    # Text processing helpers
│
├── pipelines/                    # CLI pipeline scripts
│   ├── process_candidates.py     # Normalize raw JSONL
│   ├── parse_job_description.py   # Parse JD text → JSON rubric
│   ├── build_candidate_index.py  # Build FAISS index from normalized data
│   ├── retrieve_candidates.py    # FAISS retrieval for a JD
│   ├── rerank_candidates.py      # Cross-encoder reranking
│   ├── rank_candidates.py        # Full pipeline: retrieve → rerank → score → export
│   ├── score_candidates.py       # Score reranked candidates → shortlist.json
│   └── generate_submission.py    # Convert shortlist.json → submission.csv
│
├── config/                       # Configuration files
│   ├── ranking_config.json       # Main pipeline config (thresholds, weights, toggles)
│   └── shortlist_thresholds.json # Scoring eligibility thresholds
│
├── tests/                        # Test suite (22 tests, all passing)
│   ├── test_health.py            # API health check
│   ├── test_jd_parser.py         # JD parsing accuracy
│   ├── test_normalization.py     # Profile normalization
│   ├── test_ranking.py           # Ranking logic + tier classification
│   ├── test_scoring.py           # Scoring components + edge cases
│   ├── test_reranking.py         # Reranker sorting
│   ├── test_retrieval.py        # FAISS retrieval
│   └── test_submission.py        # CSV schema validation
│
├── data/
│   ├── index/                    # FAISS index + metadata (generated)
│   ├── output/                   # Generated outputs
│   │   ├── submission.csv        # Final submission (100 rows)
│   │   ├── shortlist.json        # Full scoring details (100 candidates)
│   │   ├── shortlist.csv         # Full scoring details (CSV)
│   │   └── ranking_debug.json    # Debug output with stats
│   └── processed/                # Normalized data + parsed JD
│       └── job_rubric.json       # Structured JD rubric
│
├── generate_submission.py        # Standalone submission generator
├── build_full_index.py           # Standalone FAISS index builder
├── requirements.txt              # Python dependencies
├── job_description.md            # Input JD
├── submission_spec.md            # Organizer's submission specification
├── sample_submission.csv         # Format reference
├── candidate_schema.json         # Profile schema reference
└── README.md                     # This file
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Web framework | FastAPI + Uvicorn |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Reranking | `sentence-transformers` CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| Vector search | `faiss-cpu` (IndexFlatIP) |
| Config | Pydantic dataclasses + JSON |
| Testing | pytest |
| Data format | JSONL (profiles), JSON (rubric/config), CSV (submission) |

All models run on **CPU only**. No GPU required. No external API calls during ranking.

---

## Scoring / Ranking Logic

### Hard-negative detection (9 rules)

Candidates are hard-rejected if they match any of these patterns:
1. **Non-technical primary role** without production ML career evidence
2. **Pure research** background without production deployment
3. **Consulting-only** career (TCS/Infosys/Wipro/Accenture/etc.) without product-company experience
4. **LangChain/tutorial/demo-only** AI experience without production ML/search
5. **Non-engineering role** with only GenAI/tooling experimentation
6. **CV/speech/robotics-only** without NLP/IR evidence
7. **No recent production coding** (< 0.25 activity signal)
8. **Extreme notice period** (> 150 days)
9. **Zero technical depth** (no search/ranking/retrieval evidence + non-ML title)

### Semantic fit scoring (7 dimensions)

| Dimension | What it measures |
|-----------|-----------------|
| Python strength | Explicit Python evidence in skills/career |
| Embedding/retrieval | Evidence of embeddings, vector DBs, dense retrieval |
| Search/ranking | Evidence of search ranking, recommendation, LTR |
| Evaluation frameworks | NDCG, MRR, MAP, offline benchmarks, A/B testing |
| Production ML | Production deployment language in profile |
| Product-company context | Product/SaaS/startup experience vs consulting |
| Experience fit | Within target band (4-12 years) |

### Composite scoring

```
final_score = Σ(weight_i × component_i) - contradiction_penalty
```

Components: retrieval_score (calibrated), rerank_score (calibrated), critical_skill_fit, must_have_skill_fit, preferred_skill_fit, experience_fit, domain_fit, role_fit, profile_confidence

### Tier classification

- **Eligible**: ≥2 critical skills + aligned role + must-have coverage ≥35% + experience fit ≥0.5
- **Borderline**: Partial match, some gaps, but not disqualified
- **Reject**: Hard disqualifier OR score too low to be plausible

### Reasoning generation

Each candidate gets a unique, evidence-backed explanation:
- **Summary**: `"{strength_tier}: {years} years as {role_family} with {top3_skills}. Key evidence: {snippet}"`
- **Explanation**: Full breakdown of matched skills, missing skills, evidence snippets, domain signals, preferred skills, risks
- **Risk flags**: Only meaningful flags (below target experience, missing eval metrics for weak candidates, weak production signal, inferred role)
- **Evidence snippets**: 2-3 short phrases extracted from the candidate's profile that directly support the ranking

---

## Inputs and Outputs

### Inputs

| File | Description | Size |
|------|-------------|------|
| `candidates.jsonl` | 100,000 candidate profiles (JSON Lines) | ~465 MB |
| `job_description.md` | Free-text job description | ~5 KB |

### Outputs

| File | Description | Schema |
|------|-------------|--------|
| `data/output/submission.csv` | **Final submission** — top 100 ranked candidates | `candidate_id, rank, score, reasoning` |
| `data/output/shortlist.json` | Full scoring details for 100 candidates | JSON with components, evidence, snippets, risks |
| `data/output/shortlist.csv` | Same data in CSV format | 25 columns including readable score, strengths, gaps |
| `data/output/ranking_debug.json` | Pipeline debug output with stats | JSON with job_title, stats, top_20, selected |
| `data/processed/job_rubric.json` | Structured JD rubric | JSON with must_haves, disqualifiers, priorities |
| `data/index/candidates.index.faiss` | FAISS vector index | Binary (146 MB) |
| `data/index/candidates.metadata.json` | Candidate previews | JSON (45 MB) |

---

## How to Run

### Prerequisites

- Python 3.11+
- 16 GB RAM
- ~2 GB disk space for index + models

### Setup

```bash
# Clone the repository
git clone https://github.com/smallBrat/Intelligent-Candidate-Discovery.git
cd Intelligent-Candidate-Discovery

# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows
# source .venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Full pipeline (reproduce submission)

```powershell
# 1. Normalize candidate profiles
python -m pipelines.process_candidates `
  --input candidates.jsonl `
  --output data/processed/candidates.normalized.jsonl

# 2. Parse job description
python -m pipelines.parse_job_description `
  --input job_description.md `
  --output data/processed/job_rubric.json

# 3. Build FAISS index
python -m pipelines.build_candidate_index `
  --input data/processed/candidates.normalized.jsonl `
  --output-dir data/index

# 4. Run full ranking pipeline (retrieve → rerank → score → shortlist)
python -m pipelines.score_candidates `
  --parsed-job data/processed/job_rubric.json `
  --candidates data/processed/candidates.normalized.jsonl `
  --index data/index/candidates.index.faiss `
  --metadata data/index/candidates.metadata.json `
  --output-json data/output/shortlist.json `
  --output-csv data/output/shortlist.csv

# 5. Generate submission.csv
python generate_submission.py
```

### Run tests

```bash
pytest -q
```

### Tune configuration

Edit `config/ranking_config.json` to adjust:
- `shortlist_limit` — number of candidates to select (default: 100)
- `retrieval_pool_size` — FAISS candidates to retrieve (default: 500)
- `min_semantic_composite` — minimum score threshold (default: 0.32)
- `hard_reject_*` — toggle disqualifier rules
- `weights` — scoring component weights

---

## Submission Format

The final `submission.csv` follows the organizer's exact schema:

```csv
candidate_id,rank,score,reasoning
CAND_0046064,1,0.8571,Senior NLP Engineer with 8.9 yrs; 7 core skills including Embeddings, Retrieval; response rate 0.78.
CAND_0005260,2,0.8535,Senior NLP Engineer with 5.2 yrs; 7 core skills including Embeddings, Retrieval; response rate 0.86.
...
CAND_0079284,100,0.7171,Machine Learning Engineer with 4.9 yrs; 4 core skills including Embeddings, Ranking; response rate 0.79; no explicit python evidence.
```

**Constraints satisfied:**
- Exactly 100 data rows + 1 header
- Ranks 1-100, each exactly once
- Scores monotonically non-increasing
- All candidate IDs exist in the dataset
- Reasoning is unique per candidate (100/100 unique)
- Reasoning references specific profile facts (title, years, skills, response rate)
- Bottom-third candidates include honest gap notes

---

## Evaluation / Quality Checks

### Automated tests (22 tests, all passing)

- `test_health.py` — API health endpoint
- `test_jd_parser.py` — JD parsing accuracy (title, role, skills, experience, location)
- `test_normalization.py` — Profile normalization handles missing/noisy fields
- `test_ranking.py` — Tier classification, hard rejects, submission columns
- `test_scoring.py` — 12 tests covering strong candidates, false positives, borderline cases, contradictions, score calibration, shortlist pipeline
- `test_reranking.py` — Reranker sorting and linkage
- `test_retrieval.py` — FAISS embedding and retrieval
- `test_submission.py` — CSV schema matches sample

### Manual validation

```bash
# Verify submission format
python audit_submission.py
```

Checks: header, row count, rank sequence, score format, monotonicity, ID validity, reasoning uniqueness, hallucination spot-check.

---

## Design Decisions

### Why hybrid retrieve → rerank → score?

- **Retrieval** (FAISS) narrows 100K → 500 in ~85 seconds. Running full evidence scoring on all 100K would be prohibitively slow.
- **Reranking** (cross-encoder) adds precision by computing full JD-candidate relevance scores.
- **Evidence scoring** provides interpretability and recruiter trust — you can explain *why* each candidate is ranked where they are.

### Why two separate scoring systems?

The codebase contains two scoring paths:
1. **`app/ranking/`** — the original `RankingConfig` / `RankingPipeline` system (used by `rank_candidates.py`)
2. **`app/services/`** — the `ScoringConfig` / `score_candidates` system (used by `score_candidates.py`)

The `score_candidates.py` pipeline is the one that produces the final submission. It uses a more granular scoring model with 9 weighted components and explicit critical/must-have/preferred skill buckets. The `ranking/` system is retained for compatibility with `rank_candidates.py` and the original test suite.

### Why compact reasoning in CSV?

The organizer's sample submission uses short, scannable reasoning: `"Senior AI Engineer with 7 years building RAG systems at product companies; strong recent engagement and Bangalore-based."` Our CSV follows this style — one sentence, specific facts, recruiter-friendly. The full detailed explanation (with evidence snippets, risk flags, all matched/missing skills) is available in `shortlist.json` for anyone who wants to dig deeper.

### Why CPU-only, no external APIs?

The hackathon spec enforces this constraint because a real recruiting system can't call GPT-4 per candidate at scale. Our system uses compact local models (`all-MiniLM-L6-v2` for embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking) that run efficiently on CPU.

---

## Limitations

- **Skill evidence is text-based**: The system detects skills by keyword/pattern matching in profile text. It cannot verify whether a candidate actually used a skill deeply — only whether it appears in their profile.
- **Reasoning quality depends on profile text**: If a candidate's profile is sparse or uses non-standard terminology, the evidence snippets and reasoning may be less informative.
- **Retrieval recall**: The FAISS index retrieves the top 500 candidates by semantic similarity. It's possible (though unlikely) that a strong candidate with unusual vocabulary is missed.
- **Hard-negative rules are conservative**: The 9 disqualifier rules are designed to catch clear mismatches. Edge cases (e.g., a researcher who also shipped production systems) may be incorrectly flagged.
- **Evaluation metrics rarely mentioned**: Almost no candidates explicitly mention NDCG/MRR/MAP in their profiles, so the system can't distinguish between "didn't mention" and "doesn't know."
- **Location/relocation is not a hard filter**: The system scores location fit but doesn't reject candidates who are unwilling to relocate.

---

## Future Improvements

- **Deeper evidence extraction**: Use NER or relation extraction to identify specific systems, metrics, and impact numbers from profile text
- **Learned skill equivalence**: Map "built a recommendation engine" → "has ranking/retrieval experience" using a learned ontology
- **Full-pool scoring**: For higher quality, score all 100K candidates (requires ~30 min or batch optimization)
- **Feedback loop**: Incorporate recruiter feedback (accepted/rejected hires) to refine weights
- **Multi-JD support**: Extend to rank candidates against multiple JDs simultaneously
- **Explainability dashboard**: A web UI that shows why each candidate was ranked where they are, with drill-down into evidence

---

## Why This Submission Stands Out

1. **JD-aware, not keyword-matched**: The system parses the job description into structured evaluation criteria and reasons about what the JD actually means — not just what words appear.

2. **Evidence-backed ranking**: Every score is decomposed into interpretable sub-scores (Python strength, retrieval evidence, ranking experience, evaluation frameworks, production ML, domain fit). Every candidate gets unique, specific reasoning.

3. **Hard-negative detection**: 9 explicit disqualifier rules catch candidates who look good on paper but don't match the JD's explicit "do not want" criteria.

4. **Honest about gaps**: The system flags its own limitations — missing skills, weak production signals, inferred roles — rather than presenting every candidate as a perfect fit.

5. **Submission-ready**: The final CSV matches the organizer's exact format, with concise, differentiated, evidence-backed reasoning for all 100 candidates.

6. **Reproducible**: The full pipeline is documented, tested, and runs in 2.6 minutes on CPU within 1 GB RAM.

---

## Author

Built for the Redrob AI Hackathon — Intelligent Candidate Discovery & Ranking Challenge.
