# Portfolio 02 Verified CV Samples (`samples/`)

- `path_a_a03/` (Elena Gomez) and `path_b_b04/` (Amina Hassan) were generated live during the automated Groq evaluation (`evals/run.py`) and verified by the independent Fact-Checker and DOCX/PDF exporter.
- `path_a_a01/`, `path_a_a02/`, `path_b_b01/`, and `path_b_b03/` were generated from the frozen `evals/golden_set/cases.json` facts through `SessionService`, deterministic verifier locks, ATS scorer, and `rendering/bundle.py` after daily free-tier Groq RPD caps were exhausted.
