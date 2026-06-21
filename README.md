# Redrob Candidate Ranking System

Hybrid candidate ranking system for the Redrob hackathon. The final solution will parse the job description, normalize candidate profiles, retrieve semantically relevant candidates, rerank them with structured scoring, and export a submission-ready top-100 CSV.

- FastAPI app entrypoint
- Central config and logging modules
- Package structure for models, services, utilities, and pipelines
- Starter environment file

- `pipelines/` - offline scripts
- `prompts/` - prompt templates
- `outputs/` - exported rankings and reports
- `tests/` - automated tests

## Local setup

1. Create and activate a Python 3.11+ virtual environment.
1. Install dependencies:

```bash
pip install -r requirements.txt
```

1. Copy environment variables:

```bash
Copy-Item .env.example .env
```

1. Run the API:

```bash
uvicorn app.main:app --reload
```

1. Check health:

```bash
curl http://127.0.0.1:8000/health
```

## Run tests

```bash
pytest -q
```

## Generate submission CSV (top 100)

JD-aware ranking pipeline (retrieve → rerank → evidence scoring → shortlist):

```powershell
# 1. Normalize full candidate file
& ".venv\Scripts\python.exe" -m pipelines.process_candidates --input candidates.jsonl --output data/processed/candidates.normalized.jsonl

# 2. Build index + parse JD (if not already done)
& ".venv\Scripts\python.exe" -m pipelines.build_candidate_index --input data/processed/candidates.normalized.jsonl --output-dir data/index
& ".venv\Scripts\python.exe" -m pipelines.parse_job_description --input <jd.txt> --output data/processed/job_rubric.json

# 3. Rank and export submission CSV (exact sample_submission.csv schema)
& ".venv\Scripts\python.exe" -m pipelines.rank_candidates `
  --jd data/processed/job_rubric.json `
  --candidates data/processed/candidates.normalized.jsonl `
  --output data/output/submission.csv `
  --debug-json data/output/ranking_debug.json
```

Tune thresholds in `config/ranking_config.json` (`shortlist_limit`, `min_semantic_composite`, `retrieval_pool_size`, hard-reject flags, etc.).

## Notes

This repository will stay CPU-friendly and fully local at ranking time to satisfy the hackathon constraints.
