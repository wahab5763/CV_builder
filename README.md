# AI CV Builder & Optimizer

Production-grade, multi-agent CV Builder & Optimizer behind a FastAPI REST API enforcing a strict **zero-fabrication ("Never Invent")** verification rule.

## Status (Day 1 — Foundation Complete)
- [x] Centralized `config.py` with `SecretStr` env-only secrets & operational caps
- [x] Strict Pydantic v2 contracts (`schemas.py`) with revision locks & fact provenance
- [x] Dual-backend `SessionRepository` (`SqliteSessionStore` for dev/CI + `PostgresSessionStore` for multi-worker cloud)
- [x] PII/Secret-masked JSON logging & Langfuse tracing adapter (`telemetry/`)
- [x] FastAPI skeleton (`main.py`) with `/health/live`, `/health/ready`, request IDs, and standardized `ErrorEnvelope`
- [x] Containerized `Dockerfile` (Python 3.12 + LibreOffice + ATS fonts) & `docker-compose.yml`
- [ ] Day 2: Layout-aware `parsing/`, `guardrails.py` (`G01–G08`), 5 Agents + LangGraph `StateGraph` + `notebooks/N01–N06`
- [ ] Day 3: `rendering/`, 70/10/10/10 ATS scorer, full API + accessible UI, Langfuse dashboard & cloud deploy
- [ ] Day 4: 15-case golden evaluation + single-agent baseline (`EVAL.md`), `DESIGN.md`, `samples/`, `docs/evidence/`

## Quickstart (Local Development)

```bash
cp .env.example .env
# Add your LLM API key to .env (never commit .env)
uvicorn main:app --reload
```

Open Swagger UI at `http://127.0.0.1:8000/docs`.

## Running Tests

```bash
pytest
```
