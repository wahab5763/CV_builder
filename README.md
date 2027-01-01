# AI CV Builder & Optimizer

Production-grade, multi-agent CV Builder & Optimizer behind a FastAPI REST API enforcing a strict **zero-fabrication ("Never Invent")** verification rule.

## Status (Day 3 — Full Service & Frontend Complete)
- [x] Centralized `config.py` with `SecretStr` env-only secrets & operational caps
- [x] Strict Pydantic v2 contracts (`schemas.py`) with revision locks & fact provenance
- [x] Dual-backend `SessionRepository` (`SqliteSessionStore` for dev/CI + `PostgresSessionStore` for multi-worker cloud)
- [x] PII/Secret-masked JSON logging & Langfuse tracing adapter (`telemetry/`)
- [x] Layout-aware PDF & DOCX parsing + `G01–G08` input/output guardrails
- [x] 5 Specialized Agents + Deterministic Controller + 70/10/10/10 ATS Scorer
- [x] Single-source ATS DOCX & PDF renderer + post-render audit (`rendering/`)
- [x] Multi-turn FastAPI routes (`/api/v1/sessions/...`), owner cookie isolation, rate limits & OpenAPI `/docs`
- [x] Accessible 5-screen HTML/CSS/JS frontend (`frontend/`) with Agent Activity & Change Log
- [ ] Day 4: Full 15-case reproducible evaluation (`EVAL.md`), `samples/`, `docs/evidence/` & cloud URL deploy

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
cp .env.example .env
# Add your GROQ_API_KEY (or OPENAI_API_KEY) to .env
uvicorn main:app --reload
```

- **Web App:** `http://127.0.0.1:8000/`
- **Swagger UI (OpenAPI):** `http://127.0.0.1:8000/docs`

## Running Lint & Tests

```bash
ruff check .
pytest -v
```
