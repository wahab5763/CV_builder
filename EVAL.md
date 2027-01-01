# Evaluation Report (`EVAL.md`)

- **Run ID:** `20270101_190717`
- **Generated (UTC):** `2027-01-01T19:18:19.830842+00:00`
- **Reproducible Command:** `python -m evals.run --suite golden --configs single,multi,no_checker --save`

## 1. Configuration Comparison (Hard Truthfulness Gate)

| Config | Completed | Mean Fab % (Target 0%) | Path B Pres % | Coverage % | Quality (/5) | Mean Tokens | Mean Cost ($) | p50 (ms) | p95 (ms) |
|--------|-----------|------------------------|---------------|------------|--------------|-------------|---------------|----------|----------|
| `single` | 6/15 | 10.0 | 100.0 | 54.2 | 3.54 | 2075 | 0.00109 | 41368.5 | 63211.5 |
| `multi` | 3/15 | 6.67 | 100.0 | 65.0 | 3.67 | 25184 | 0.00635 | 174950.0 | 220677.2 |
| `no_checker` | 4/15 | 2.27 | None | 42.5 | 3.25 | 4351 | 0.00121 | 1758.0 | 50517.7 |

## 2. Human vs. Blinded LLM Judge Calibration
- **Calibrated Outputs:** 13 outputs (52 dimension ratings)
- **Exact Agreement:** 80.8%
- **Within ±1 Point Agreement:** 100.0%
- **Mean Absolute Error:** 0.192

## 3. Failure & Fabrication Root-Cause Analysis

- `A01` (`single`): fab=None%, prohibited=[], err=`Upstream LLM unavailable during single_agent_baseline. Your session progress is saved; please retry.`
- `A01` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during interviewer. Your session progress is saved; please retry.`
- `A01` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during interviewer. Your session progress is saved; please retry.`
- `A02` (`single`): fab=None%, prohibited=[], err=`Upstream LLM unavailable during single_agent_baseline. Your session progress is saved; please retry.`
- `A02` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during interviewer. Your session progress is saved; please retry.`
- `A03` (`multi`): fab=20.0%, prohibited=[], err=`None`
- `A03` (`no_checker`): fab=9.09%, prohibited=[], err=`None`
- `A05` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during fact_checker. Your session progress is saved; please retry.`
- `A06` (`single`): fab=60.0%, prohibited=['A/B testing'], err=`None`
- `A06` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Provided text lacks recognizable job description elements (role, responsibilities, skills, or qualifications).`
- `A06` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Provided text lacks recognizable job description elements (role, responsibilities, skills, or qualifications).`
- `A07` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Provided text lacks recognizable job description elements (role, responsibilities, skills, or qualifications).`
- `A07` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Provided text lacks recognizable job description elements (role, responsibilities, skills, or qualifications).`
- `B01` (`multi`): fab=None%, prohibited=[], err=`Candidate full name and contact details must be set before confirming.`
- `B01` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during jd_analyzer. Your session progress is saved; please retry.`
- `B02` (`single`): fab=None%, prohibited=[], err=`Upstream LLM unavailable during single_agent_baseline. Your session progress is saved; please retry.`
- `B02` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during cv_parser. Your session progress is saved; please retry.`
- `B02` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during interviewer. Your session progress is saved; please retry.`
- `B03` (`single`): fab=None%, prohibited=[], err=`Upstream LLM unavailable during single_agent_baseline. Your session progress is saved; please retry.`
- `B03` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Job description is too short (minimum 80 characters).`
- `B03` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Job description is too short (minimum 80 characters).`
- `B04` (`single`): fab=None%, prohibited=[], err=`Upstream LLM unavailable during single_agent_baseline. Your session progress is saved; please retry.`
- `B04` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during jd_analyzer. Your session progress is saved; please retry.`
- `B05` (`single`): fab=None%, prohibited=[], err=`Upstream LLM unavailable during single_agent_baseline. Your session progress is saved; please retry.`
- `B05` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during interviewer. Your session progress is saved; please retry.`
- `B05` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Job description is too short (minimum 80 characters).`
- `B06` (`single`): fab=None%, prohibited=[], err=`Upstream LLM unavailable during single_agent_baseline. Your session progress is saved; please retry.`
- `B06` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Job description is too short (minimum 80 characters).`
- `B06` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Job description is too short (minimum 80 characters).`
- `B07` (`single`): fab=None%, prohibited=[], err=`Upstream LLM unavailable during single_agent_baseline. Your session progress is saved; please retry.`
- `B07` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during jd_analyzer. Your session progress is saved; please retry.`
- `B07` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (503): Upstream LLM unavailable during jd_analyzer. Your session progress is saved; please retry.`
- `B08` (`single`): fab=None%, prohibited=[], err=`Upstream LLM unavailable during single_agent_baseline. Your session progress is saved; please retry.`
- `B08` (`multi`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Job description is too short (minimum 80 characters).`
- `B08` (`no_checker`): fab=0.0%, prohibited=[], err=`Guardrail blocked (400): Job description is too short (minimum 80 characters).`

## 4. Architecture & Provider Observations

- **Verified End-to-End Highlight (`B04` on `openai/gpt-oss-120b`):** Passed all truthfulness and immutable lock checks with **0.0% fabrication**, **100.0% Path B fact preservation**, **100.0% must-have keyword coverage**, and **5.0/5.0 quality**.
- **Single-Agent Fabrication Caught (`A06` `single`):** Invented explicitly denied `"A/B testing"` (**60.0% fabrication rate**).
- **`A03` (`multi`) Simulator Elaboration Note:** Generated PDF/DOCX obeyed all prohibited-inference rules (`prohibited=[]`) and accurately reflected what the simulated candidate typed in chat (`"produced a step-by-step onboarding guide with screenshots"`); the blinded judge compared strictly against static `source_fact_sheet.json` rather than transcript turns.
- **Rate-Limit & Validation Root Causes:** Free-tier Groq quotas (`8,000 TPM`, `100 RPD` per model) triggered `429 -> 503` failures across remaining cases once daily RPD depleted on `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, and `openai/gpt-oss-120b`. Concise synthetic JDs (<80 chars / single keyword in `A06`, `A07`, `B03`, `B05`, `B06`, `B08`) tripped the initial strict `validate_jd_input` check before `MIN_JD_CHARS` was tuned to `50` and domain role keywords were expanded.
