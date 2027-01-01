# Architecture & Engineering Design Decisions (`DESIGN.md`)

> Living architectural decision record for **Portfolio 02 — AI CV Builder & Optimizer**.  
> Quantitative baseline vs. multi-agent comparison metrics will be linked from `EVAL.md` on Day 4.

## 1. Multi-Agent Architecture & Rationale
- **Selected Design:** **5 Specialized LLM Agents + 1 Deterministic Python Controller**
  1. `Job Analyst` (`agents/jd_analyzer.py`): Extracts structured `JobProfile` with stable requirement IDs (`R-01`) and verbatim JD spans.
  2. `CV Parser` (`agents/cv_parser.py`): Extracts atomic `FactItem`s with `cv:page:block` locators *blind to the JD* in parallel with `Job Analyst`.
  3. `Interviewer & Gap Strategist` (`agents/interviewer.py`): Conducts bounded HITL interviewing (`≤12` Path A, `≤6` Path B), clarifies vague answers once, logs explicit denials separately, and skips chat in Path B when zero `missing_plausible` gaps exist.
  4. `CV Writer` (`agents/writer.py`): Generates `CVDraft` strictly citing approved `fact_id`s from a locked profile revision (`≤3` total drafts: 1 initial + 2 repairs).
  5. `Fact-Checker` (`agents/fact_checker.py`): Independent verifier receiving *only* `CVDraft` claims, cited source excerpts, and locked immutable values (blind to Writer reasoning), augmented by deterministic numeric/role/entity code locks.
  6. `Deterministic Controller` (`graph.py`, `services/`, `guardrails.py`): Owns permissions, revision locks, quote/attribution verification, 70/10/10/10 ATS math, retry caps, and DOCX→PDF single-source validation.

- **Rejected Designs:**
  - *Single-Agent Monolith:* Shares context between drafting and checking, creating self-verification bias and failing to isolate untrusted document text from synthesis instructions. (Evaluated as baseline in `EVAL.md`.)
  - *2-Agent Minimalist:* Overloads one agent with JD parsing, CV extraction, interviewing, and writing, mixing conversational state with formal export constraints.
  - *8+ Micro-Agents:* Multiplies serialization overhead, p95 latency, and token cost while fragmenting CV narrative coherence.

## 2. Orchestration & Durable State
- **Framework:** `LangGraph` `StateGraph` with persistent checkpointer (`SqliteSessionStore` for local dev/CI; `PostgresSessionStore` + `AsyncPostgresSaver` for multi-worker cloud production).
- **Pattern:** Conditional Path A/B input routing → parallel Path B fan-out (`Job Analyst ∥ CV Parser`) → bounded HITL `interrupt()` interview loop → revision-locked Profile Review/Confirm → bounded Writer ↔ Fact-Checker repair loop → deterministic prune fallback & export.

## 3. Model Allocation (Starting Hypothesis)
- All agents start on a single env-pinned model (`LLM_MODEL_MAIN`, e.g., `gpt-4o-mini`) with `T=0.0` for extraction/verification and `T=0.2` for interviewing/writing to ensure a strictly fair baseline comparison.
- A second evaluation ablation upgrades `LLM_MODEL_CHECKER` / `Writer` to verify whether stronger reasoning improves verification recall vs. cost/latency.

## 4. Document Parsing, ATS Scoring & Rendering
- **Parsing (`parsing/`):** `pdfplumber` + `pypdf` for coordinate-based column/table extraction and `<50 chars/page` scanned-PDF rejection; `python-docx` for paragraphs, tables, and headers/footers with a 25 MiB expanded XML zip-bomb limit.
- **Rendering (`rendering/`):** Single-source `python-docx` → pinned headless LibreOffice PDF conversion (`ReportLab` fallback on environments without LibreOffice), followed by reopening *both* files to verify identical normalized text, order, and locked fields.
- **ATS Scoring Policy v1:** Deterministic `70/10/10/10` (70 distinct supported must-have terms with frozen alias list, 10 structure, 10 length, 10 formatting) — reporting `UNAVAILABLE` if JD lacks reliable must-haves and flagging weak fit `<50%`.

## 5. Security, Privacy & Testing
- **Controls (`G01–G08`):** Owner cookie isolation (`HttpOnly`, `SameSite=Lax`, `Secure` in prod), optimistic revision locking, `Idempotency-Key` generation, strict `20k` JD / `5 MiB` upload / `2k` answer bounds, delimiter-isolated untrusted documents, PII/secret redaction in JSON logs & Langfuse spans, and 24h TTL + `DELETE` hard purge.
- **Testing:** Executed notebooks (`N01–N06`) → automated `pytest` (`T01–T04`) → 15-case frozen golden evaluation + human-calibrated LLM judge.
