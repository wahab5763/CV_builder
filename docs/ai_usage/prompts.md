# System & Development Prompts Record (Section 9)

## 1. Agent System Prompts (Versioned in `agents/prompts/`)
- `agents/prompts/jd_analyzer_v1.txt`: Extracts `JobProfile` spans & requirements from `<untrusted_jd>`.
- `agents/prompts/cv_parser_v1.txt`: Extracts atomic `FactItem`s + verbatim bullets blind to JD from `<untrusted_cv>`.
- `agents/prompts/interviewer_v1.txt`: Plans 1 targeted question per turn, detects vague answers, logs denials & conflicts, respects fresh-grad/refusal stop rules.
- `agents/prompts/writer_v1.txt`: Drafts CV strictly from `CONFIRMED_FACTS` citing `supporting_fact_ids` + `change_log`.
- `agents/prompts/fact_checker_v1.txt`: Independent blind auditor flagging `UNSUPPORTED`, `EXAGGERATED`, `MISATTRIBUTED`, and `IMMUTABLE_MISMATCH`.

## 2. Evaluation & Baseline Prompts
- `baseline/single_agent.py` (`SINGLE_AGENT_SYSTEM_PROMPT`): Single-pass monolith baseline using identical Golden Rule & schema constraints.
- `evals/sim_user.py` (`SIM_USER_SYSTEM_PROMPT`): Simulated candidate restricted strictly to its hidden synthetic fact sheet.
- `evals/judge.py` (`JUDGE_SYSTEM_PROMPT`): Blinded 1–5 rubric judge and claim support auditor.

## 3. Architectural & Development Prompts Used
1. Analyzed `Portfolio-02-AI-CV-Builder.pdf` alongside `AI-CV-Builder-Plan.pdf` and `detailed_plan.pdf` to synthesize the unified `project_plan.pdf`.
2. Scaffolded Day 1 foundation (`config.py`, `schemas.py`, `storage/`, `telemetry/`, `Dockerfile`).
3. Implemented Day 2 parsing, `G01–G05` guardrails, 5-agent LangGraph pipeline, 15 golden fixtures, and 3 executed Jupyter notebooks.
4. Built Day 3 ATS DOCX/PDF renderer, `SessionService`, FastAPI endpoints, accessible 5-screen SPA, and 20-test `pytest` suite.
5. Built Day 4 reproducible evaluation harness, human calibration, sample exports, and evidence/monitoring artifacts.
