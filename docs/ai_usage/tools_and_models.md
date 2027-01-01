# Tools, Models, and Configuration Disclosure (Section 9)

## Frameworks & Libraries
- **Orchestration:** `LangGraph` (`1.3.6`) with typed `CVGraphState`, parallel Path B fan-out, and HITL `interrupt()`.
- **API & Validation:** `FastAPI` (`0.170.9`) + `Pydantic v2` (`2.14.4`) + `pydantic-settings` (`2.16.4`).
- **Parsing & Export:** `pdfplumber` (`0.11.11`) + `pypdf` (`7.4.2`) + `python-docx` (`1.2.0`) + `reportlab` (`5.2.0`) / headless LibreOffice inside Docker.
- **Storage & Tracing:** `SQLite` (WAL mode) for dev/CI + `PostgreSQL` (`psycopg 3.3.11`) for production; `Langfuse` (`5.4.0`) + PII-masked JSON logger.
- **Quality & Testing:** `pytest` (`9.2.0`), `ruff` (`0.17.8`), `jupyter_client` / `ipykernel`.

## LLM Models & Temperature Settings
| Role | Provider | Model ID | Reasoning / Temp | Purpose |
|------|----------|----------|------------------|---------|
| Job Analyst / CV Parser / Interviewer | Groq | `openai/gpt-oss-20b` | `low` / `T=0.0–0.2` | Fast structured extraction & bounded Q&A |
| CV Writer | Groq | `openai/gpt-oss-120b` | `low` / `T=0.2` | Grounded synthesis citing `fact_id`s |
| Independent Fact-Checker | Groq | `qwen/qwen3.8-27b` | `T=0.0` | Cross-family semantic verification |
| Blinded Eval Judge | Groq | `openai/gpt-oss-120b` | `T=0.0` | 1–5 rubric & factual audit |
| Simulated Candidate (Eval only) | Groq | `qwen/qwen3.8-27b` | `T=0.0` | Hidden-sheet Path A responses |

## Development AI Assistant Disclosure
- **Assistant Used:** Google Antigravity (Gemini Hydrogen High) for architecture planning, modular scaffolding, test generation, and debugging.
- **Human Ownership:** All schemas, prompts, guardrails, evaluation cases, and metrics were reviewed, executed, and verified by the repository author.
