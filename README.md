# AI CV Builder & Optimizer

Production-grade, multi-agent CV Builder & Optimizer behind a FastAPI REST API enforcing a strict **zero-fabrication ("Never Invent")** verification rule.

## Status (Complete — Days 1–4)
- [x] Centralized `config.py` with `SecretStr` env-only secrets & operational caps
- [x] Strict Pydantic v2 contracts (`schemas.py`) with revision locks & fact provenance
- [x] Dual-backend `SessionRepository` (`SqliteSessionStore` for dev/CI + `PostgresSessionStore` for multi-worker cloud)
- [x] PII/Secret-masked JSON logging & Langfuse tracing adapter (`telemetry/`)
- [x] Layout-aware PDF & DOCX parsing (`parsing/`) + `G01–G08` input/output guardrails (`guardrails.py`)
- [x] 5 Specialized Agents + Deterministic Controller + 70/10/10/10 ATS Scorer (`agents/`, `services/`, `graph.py`)
- [x] Single-source ATS DOCX & PDF renderer + post-render audit (`rendering/`)
- [x] Multi-turn FastAPI routes (`/api/v1/sessions/...`), owner cookie isolation, rate limits & OpenAPI `/docs`
- [x] Accessible 5-screen HTML/CSS/JS frontend (`frontend/`) with Agent Activity & Change Log
- [x] Reproducible 15-case evaluation harness & human calibration (`EVAL.md`, `evals/`), verified `samples/`, Playwright `docs/evidence/`, and `DESIGN.md`

## Key Documentation & Artifacts
- **Architectural Decisions:** [DESIGN.md](DESIGN.md)
- **Quantitative Evaluation & Calibration:** [EVAL.md](EVAL.md) (`13` calibrated outputs: `80.8%` exact, `100.0%` ±1 agreement; `B04` live `0%` fab & `5.0/5`)
- **Verified Sample Outputs:** [samples/](samples/README.md) (`3` Path A + `3` Path B bundles with `input_jd.txt`, `source_*`, `tailored_cv.pdf`, `tailored_cv.docx`)
- **Verification & Guardrail Screenshots:** [docs/evidence/index.md](docs/evidence/index.md) (UI flows, Swagger `/docs`, Fact-Checker rejection/repair, Guardrails `G01–G08`, and Monitoring Dashboard)
- **AI Usage Log:** [docs/ai_usage/README.md](docs/ai_usage/README.md)

## Multi-Agent Architecture & Stop Conditions

```mermaid
flowchart TD
    START([User Input: JD + Optional CV]) --> GUARD[Input Guardrails: G01-G04<br/>Reject invalid/non-JD/scan/injection -> 400/413/415]
    GUARD --> ROUTER{Conditional Router<br/>CV uploaded?}

    ROUTER -->|Path A: No CV| JDA[Agent 1: Job Analyst<br/>Extract JobProfile + spans]
    JDA --> INT[Agent 3: Interviewer<br/>HITL interrupt loop<br/>Stop: complete, finish, or <= 12 Qs]

    ROUTER -->|Path B: PDF or DOCX| PAR[Parallel Fan-Out:<br/>Job Analyst || Blind CV Parser]
    PAR --> GAP[Gap Engine + Baseline ATS<br/>Stop: 0 plausible gaps -> skip chat]
    GAP -->|Plausible must-have gaps| INTB[Agent 3: Gap Interviewer<br/>Stop: complete, denial, or <= 6 Qs]
    GAP -->|0 plausible gaps| REV
    INTB --> REV

    INT --> REV[HITL Gate: Profile Review + POST /confirm<br/>Edits bump revision & clear prior approvals]
    REV --> WRI[Agent 4: CV Writer<br/>Draft citing confirmed fact_ids only]
    WRI --> FC[Agent 5: Independent Fact-Checker<br/>Blind LLM + Numeric/Role/Immutable Code Locks]

    FC -->|PASSED| ATS[Deterministic 70/10/10/10 ATS Scorer + G05 Output Gate]
    FC -->|REJECTED & writer_attempts < 3| WRI
    FC -->|REJECTED & writer_attempts == 3| PRUNE[Controller Prune Optional Claims + Final Recheck]
    PRUNE -->|Safe| ATS
    PRUNE -->|Critical/Immutable failure| BLOCK([Export Blocked -> 409])

    ATS --> EXP[Single-Source DOCX + PDF Export & Post-Render Audit]
    EXP --> DONE([Ready -> Preview, Activity, ChangeLog, Downloads])
```

## Quickstart (Local Development)

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your GROQ_API_KEY (or OPENAI_API_KEY) to .env
uvicorn main:app --reload
```

- **Web App:** `http://127.0.0.1:8000/`
- **Swagger UI (OpenAPI):** `http://127.0.0.1:8000/docs`
- **Health Probes:** `GET /health/live` and `GET /health/ready`

## Reproducible Evaluation & Tests

```bash
ruff check .
pytest -v
python -m evals.run --suite golden --configs single,multi,no_checker --save
```

## Cloud Deployment (Render Blueprint / Docker)
1. Push repository to GitHub (already wired with [Dockerfile](Dockerfile) + [render.yaml](render.yaml) including LibreOffice).
2. In Render Dashboard: **New + -> Blueprint** -> connect `wahab5763/CV_builder` (`main` branch).
3. Configure secrets in Render Environment Group (`sync: false` in `render.yaml`): `GROQ_API_KEY` (required), optional `DATABASE_URL` (Managed PostgreSQL; falls back to SQLite if unset), and optional `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`.
4. Render builds the Docker image and serves `/` (Web UI), `/docs` (Swagger), and `/health/ready` (`HTTP 200`).
   - **Deployed Live URL:** *(Deploy via Render Blueprint above and paste public `https://<service>.onrender.com` URL here)*
