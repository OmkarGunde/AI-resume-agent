# AI Resume Ranker Agent

Autonomous recruiter-agent system for resume discovery, ranking, shortlisting, and recruiter notifications.

This project is designed for real-world hiring workflows, not just one-shot ranking.

## Problem

Recruiters lose time reviewing large resume batches manually and struggle to maintain consistent, explainable decisions.

## Solution

This app runs an AI-assisted recruiter pipeline:

1. Discover candidate PDFs (manual upload, local folders, URL lists, or `auto_resumes`)
2. Parse resumes (PyMuPDF + OCR fallback)
3. Score candidates with deterministic ranking (semantic + skills + interest)
4. Enrich candidate reasoning with optional LLM insights (Gemini/Ollama)
5. Shortlist top candidates with thresholds
6. Execute background jobs, scheduling, and automations
7. Notify recruiters by email and dashboard alerts

## Why This Is an Agent (Not Just a Pipeline)

Jobs follow an explicit agent loop:

- `observe`: collect inventory and job context
- `think`: evaluate ranking quality per source
- `decide`: finalize output or expand source search
- `act`: switch source / send notifications / finalize run
- `evaluate`: store metrics, trace, and outcomes

Each job stores:

- `agent_trace`: operational step log
- `agent_decisions`: reasoning + action log
- `metrics`: measurable business outcomes (time, cost, throughput)
- `agent_summary`: iteration and source-selection summary

## Architecture

### Backend

- FastAPI service (`app.py`)
- APScheduler for delayed and recurring jobs
- SQLite persistence for jobs, connectors, automations
- Leader lock for scheduler safety in multi-worker deployments

### Ranking Engine

- Resume text extraction: PyMuPDF
- OCR fallback: Tesseract
- Embeddings: MiniLM (`sentence-transformers/all-MiniLM-L6-v2`)
- Deterministic scoring:
  - `match_score = 0.6 * semantic_similarity + 0.4 * skill_score`
  - `combined_score = MATCH_SCORE_WEIGHT * match_score + INTEREST_SCORE_WEIGHT * interest_score`

### LLM Layer (Optional)

- `LLM_BACKEND=none|gemini|ollama`
- LLM generates:
  - `interest_label`
  - `interest_reason`
  - `candidate_reply`
  - `match_explanation`
- Deterministic ranking remains primary.
- Optional bounded score adjustment via:
  - `LLM_SCORE_ADJUSTMENT_ENABLED=true|false`
  - `LLM_SCORE_ADJUSTMENT_MAX` (default `0.05`)

## Key Design Decisions

1. Deterministic-first scoring:
   reproducible and stable rankings for recruiter trust.
2. LLM as enrichment:
   better explainability without destabilizing the core ranking.
3. In-process scheduler + leader lock:
   simple and reliable for MVP/hackathon deployment.
4. SQLite persistence:
   low-friction state durability across restarts.
5. Agent decision timeline:
   transparent autonomous behavior for auditing and demos.

## Business Outcome Metrics

Every completed job tracks measurable impact:

- `estimated_time_saved_minutes`
- `estimated_cost_saved_usd`
- `throughput_gain_x`
- `shortlist_rate`
- `avg_match_score`
- `runtime_seconds`

Aggregate impact is available at:

- `GET /agent/impact`

## Dashboard Features

- Multi-mode execution:
  - Instant Rank
  - Async Job
  - Schedule Job
  - Auto Agent
- Job history with status and outcomes
- Agent Reasoning Timeline
- LLM runtime and score-adjust visibility
- Notification toasts + browser notifications

## APIs

### Ranking

- `POST /rank-upload`
- `POST /rank`

### Jobs

- `POST /create-job`
- `POST /schedule-job`
- `GET /jobs`
- `GET /job/{job_id}`
- `GET /job/{job_id}/timeline`

### Agent + Impact

- `POST /agent-run`
- `GET /agent/resumes`
- `GET /agent/impact`

### Connectors

- `GET /connectors`
- `POST /connectors`
- `GET /connector/{connector_id}`
- `GET /connector/{connector_id}/inventory`
- `DELETE /connector/{connector_id}`

### Automations

- `POST /agent-automation`
- `GET /automations`
- `GET /automation/{automation_id}`
- `POST /automation/{automation_id}/pause`
- `POST /automation/{automation_id}/resume`
- `POST /automation/{automation_id}/run-now`
- `DELETE /automation/{automation_id}`

### Ops

- `GET /health`

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open: `http://127.0.0.1:8000`

## Environment Variables

### Core

- `UPLOAD_ROOT`
- `MAX_UPLOAD_FILES`
- `MAX_UPLOAD_MB`
- `STATE_DB_PATH`
- `ENABLE_SCHEDULER`
- `SCHEDULER_LOCK_PATH`
- `STATE_SYNC_INTERVAL_SECONDS`
- `PRELOAD_EMBEDDING_MODEL`

### Ranking + Agent Controls

- `SHORTLIST_MIN_SCORE`
- `SHORTLIST_LIMIT`
- `AGENT_MIN_SHORTLIST_TARGET`
- `AGENT_MIN_ACCEPTABLE_TOP_SCORE`
- `AGENT_MAX_SOURCE_ITERATIONS`
- `MANUAL_REVIEW_MINUTES_PER_RESUME`
- `AUTOMATED_REVIEW_MINUTES_PER_RESUME`
- `MANUAL_COST_PER_RESUME_USD`
- `AUTOMATED_COST_PER_RUN_USD`

### LLM

- `LLM_BACKEND=none|gemini|ollama`
- `LLM_INSIGHTS_MAX_CANDIDATES`
- `LLM_MAX_RESUME_CHARS`
- `LLM_SCORE_ADJUSTMENT_ENABLED`
- `LLM_SCORE_ADJUSTMENT_MAX`

Gemini:

- `GEMINI_API_KEY`
- `GEMINI_MODEL` (default `gemini-2.5-flash`)
- `GEMINI_API_VERSION`
- `GEMINI_TIMEOUT_SECONDS`

Ollama:

- `OLLAMA_BASE_URL`
- `OLLAMA_MODEL`
- `OLLAMA_TIMEOUT_SECONDS`

### Email

- `SMTP_HOST`
- `SMTP_PORT`
- `SMTP_USERNAME`
- `SMTP_PASSWORD`
- `SMTP_FROM_EMAIL`
- `SMTP_USE_TLS`

## Deployment

This repository includes Docker/Render deployment assets.

- `Dockerfile`
- `.dockerignore`
- `render.yaml`

After deployment, verify:

- `GET /health`
- `GET /agent/impact`
- UI at `/`

## Demo Flow (Recommended)

1. Run `Auto Agent` mode with connector or `auto_resumes`
2. Open Job History and click the job
3. Show Agent Reasoning Timeline
4. Show impact stats (time saved, cost saved, throughput)
5. Open shortlisted cards with AI insights
6. Show notification/email confirmation

## Trade-offs and Future Work

Current MVP trade-offs:

- SQLite is ideal for MVP, not large-scale concurrent write loads
- In-process scheduler is practical, but a dedicated worker is better at scale
- Skill extraction is rule-based and can be improved with domain ontologies

Planned improvements:

- API auth and rate limiting
- persistent event table for long-term analytics
- distributed queue workers (Celery/RQ)
- ATS/CRM outbound integrations
