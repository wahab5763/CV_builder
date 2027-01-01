"""End-to-end FastAPI API tests covering Path A, Path B, downloads, IDOR, and HTTP error codes."""

import io
import threading
from pathlib import Path
from typing import Any

import pdfplumber
from docx import Document
from fastapi.testclient import TestClient

from agents.cv_parser import CVParserOutput, ExtractedCVFact
from agents.fact_checker import LLMFactVerdicts
from agents.interviewer import InterviewFactAddition, InterviewStepOutput
from config import Settings
from main import create_app
from schemas import (
    ChangeLogEntry,
    CVBullet,
    CVDraft,
    ExperienceBlock,
    FactCategory,
    JobProfile,
    JobRequirement,
    SkillEntry,
    SkillGroup,
)


class _SchemaFakeModel:
    """Thread-safe test double dispatching scripted responses by Pydantic schema."""

    def __init__(self, responses_by_schema: dict[str, list[Any]]) -> None:
        self._map = {k: list(v) for k, v in responses_by_schema.items()}
        self._lock = threading.Lock()
        self._schema_name = ""

    def with_structured_output(self, schema: Any, include_raw: bool = False) -> "_SchemaFakeModel":
        clone = _SchemaFakeModel.__new__(_SchemaFakeModel)
        clone._map = self._map
        clone._lock = self._lock
        clone._schema_name = schema.__name__
        return clone

    def invoke(self, messages: Any) -> dict[str, Any]:
        with self._lock:
            queue = self._map.get(self._schema_name)
            if not queue:
                raise RuntimeError(f"No scripted response left for schema '{self._schema_name}'")
            resp = queue.pop(0)
        return {"parsed": resp, "raw": None}


def _make_docx_bytes(lines: list[str]) -> bytes:
    doc = Document()
    for ln in lines:
        doc.add_paragraph(ln)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _test_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'api_e2e.db'}",
        files_storage_dir=tmp_path / "api_files",
        pdf_render_engine="reportlab",
        **overrides,
    )


def test_path_a_full_api_lifecycle_and_idor_and_delete(tmp_path: Path) -> None:
    """Path A completes full API lifecycle, enforces 409/404/IDOR, and serves PDF/DOCX."""
    job = JobProfile(
        target_role="Backend Python Developer",
        requirements=[
            JobRequirement(
                req_id="R-01",
                text="FastAPI",
                normalized_term="FastAPI",
                aliases=["fastapi"],
                priority="must_have",
                jd_span="FastAPI",
            )
        ],
    )
    fake = _SchemaFakeModel(
        {
            "JobProfile": [job],
            "InterviewStepOutput": [
                InterviewStepOutput(
                    next_question_text="Which Python web frameworks have you used?",
                    why_it_matters="FastAPI is a core requirement.",
                    target_req_id="R-01",
                ),
                InterviewStepOutput(
                    extracted_facts=[
                        InterviewFactAddition(
                            role_id="PROJ-1",
                            category=FactCategory.ACHIEVEMENT,
                            raw_value="Built two invoice endpoints in FastAPI",
                            normalized_value="built two invoice endpoints in fastapi",
                            verbatim_excerpt="I built two invoice endpoints in FastAPI",
                        )
                    ],
                    should_stop=True,
                ),
            ],
            "CVDraft": [
                CVDraft(
                    profile_revision=2,
                    header_name="Jordan Blake",
                    contact_line="jordan.blake@example.invalid",
                    summary="Python developer who built FastAPI endpoints.",
                    summary_fact_ids=["F-001"],
                    experiences=[
                        ExperienceBlock(
                            role_id="PROJ-1",
                            employer="Billing App Project",
                            title="Backend Developer",
                            date_range="2026",
                            bullets=[
                                CVBullet(
                                    claim_id="C-001",
                                    text="Built two invoice endpoints in FastAPI",
                                    supporting_fact_ids=["F-001"],
                                )
                            ],
                        )
                    ],
                    skill_groups=[
                        SkillGroup(
                            category="Backend",
                            skills=[SkillEntry(name="FastAPI", supporting_fact_ids=["F-001"])],
                        )
                    ],
                )
            ],
            "LLMFactVerdicts": [LLMFactVerdicts(verdicts=[])],
        }
    )
    app = create_app(settings_override=_test_settings(tmp_path), llm_client_override=fake)

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "AI CV Builder" in home.text

        jd = (
            "Backend Python Developer. Requirements: Python, FastAPI, automated testing. "
            "Responsibilities: build APIs."
        )
        r_start = client.post("/api/v1/sessions", data={"jd_text": jd, "mode": "A"})
        assert r_start.status_code == 201
        s_data = r_start.json()
        sid = s_data["session_id"]
        assert s_data["path"] == "A"
        assert s_data["status"] == "INTERVIEWING"
        turn_id = s_data["pending_question"]["turn_id"]

        assert client.post(f"/api/v1/sessions/{sid}/generate").status_code == 409

        r_ans = client.post(
            f"/api/v1/sessions/{sid}/answers",
            json={
                "turn_id": turn_id,
                "revision": s_data["revision"],
                "action": "reply",
                "answer": "I built two invoice endpoints in FastAPI",
            },
        )
        assert r_ans.status_code == 200
        assert r_ans.json()["status"] == "PROFILE_REVIEW"
        rev = r_ans.json()["revision"]

        r_patch = client.patch(
            f"/api/v1/sessions/{sid}/profile",
            json={
                "expected_revision": rev,
                "edits": [
                    {
                        "op": "set_header",
                        "full_name": "Jordan Blake",
                        "contact_line": "jordan.blake@example.invalid",
                    }
                ],
            },
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["revision"] == rev + 1

        r_stale = client.patch(
            f"/api/v1/sessions/{sid}/profile",
            json={"expected_revision": rev, "edits": [{"op": "set_header", "full_name": "X"}]},
        )
        assert r_stale.status_code == 409

        r_conf = client.post(f"/api/v1/sessions/{sid}/confirm")
        assert r_conf.status_code == 200
        assert r_conf.json()["confirmed_revision"] == rev + 1

        headers = {"Idempotency-Key": "idem-a-1"}
        r_gen = client.post(f"/api/v1/sessions/{sid}/generate", headers=headers)
        assert r_gen.status_code == 201
        assert r_gen.json()["status"] == "READY"
        assert r_gen.json()["final_ats"]["total_score"] == 100

        r_replay = client.post(f"/api/v1/sessions/{sid}/generate", headers=headers)
        assert r_replay.status_code == 200

        r_pdf = client.get(f"/api/v1/sessions/{sid}/files/pdf")
        assert r_pdf.status_code == 200
        with pdfplumber.open(io.BytesIO(r_pdf.content)) as pdf:
            pdf_txt = "\n".join(p.extract_text() or "" for p in pdf.pages)
        assert "Jordan Blake" in pdf_txt
        assert "FastAPI" in pdf_txt

        r_docx = client.get(f"/api/v1/sessions/{sid}/files/docx")
        assert r_docx.status_code == 200
        doc = Document(io.BytesIO(r_docx.content))
        docx_txt = "\n".join(p.text for p in doc.paragraphs)
        assert "Jordan Blake" in docx_txt

        with TestClient(app) as foreign:
            assert foreign.get(f"/api/v1/sessions/{sid}").status_code == 404

        assert client.delete(f"/api/v1/sessions/{sid}").status_code == 204
        assert client.get(f"/api/v1/sessions/{sid}").status_code == 404


def test_path_b_optimize_and_downloads(tmp_path: Path) -> None:
    """Path B skips chat when 0 plausible gaps exist and exports verified PDF/DOCX + ChangeLog."""
    job = JobProfile(
        target_role="Backend Engineer",
        requirements=[
            JobRequirement(
                req_id="R-01",
                text="FastAPI",
                normalized_term="FastAPI",
                aliases=["fastapi"],
                priority="must_have",
                jd_span="FastAPI",
            )
        ],
    )
    parsed_out = CVParserOutput(
        full_name="Rohan Verma",
        contact_line="rohan@example.invalid",
        facts=[
            ExtractedCVFact(
                role_id="ROLE-1",
                category=FactCategory.EMPLOYER,
                raw_value="FinCore Systems",
                normalized_value="fincore systems",
                source_locator="cv:docx:p2",
                verbatim_excerpt="Backend Engineer | FinCore Systems",
            ),
            ExtractedCVFact(
                role_id="ROLE-1",
                category=FactCategory.ROLE,
                raw_value="Backend Engineer",
                normalized_value="backend engineer",
                source_locator="cv:docx:p2",
                verbatim_excerpt="Backend Engineer | FinCore Systems",
            ),
            ExtractedCVFact(
                role_id="ROLE-1",
                category=FactCategory.DATE,
                raw_value="2022 - Present",
                normalized_value="2022 - present",
                source_locator="cv:docx:p2",
                verbatim_excerpt="2022 - Present",
            ),
            ExtractedCVFact(
                role_id="ROLE-1",
                category=FactCategory.ACHIEVEMENT,
                raw_value="Built REST APIs using FastAPI",
                normalized_value="built rest apis using fastapi",
                source_locator="cv:docx:p3",
                verbatim_excerpt="Built REST APIs using FastAPI.",
            ),
        ],
    )
    draft = CVDraft(
        profile_revision=1,
        header_name="Rohan Verma",
        contact_line="rohan@example.invalid",
        summary="Backend Engineer experienced with FastAPI REST APIs.",
        summary_fact_ids=["F-004"],
        experiences=[
            ExperienceBlock(
                role_id="ROLE-1",
                employer="FinCore Systems",
                title="Backend Engineer",
                date_range="2022 - Present",
                bullets=[
                    CVBullet(
                        claim_id="C-001",
                        text="Built REST APIs using FastAPI.",
                        supporting_fact_ids=["F-004"],
                    )
                ],
            )
        ],
        change_log=[
            ChangeLogEntry(
                section="Summary",
                before="(none)",
                after="Added tailored summary highlighting FastAPI.",
                reason="Aligns existing experience to target JD.",
                fact_ids=["F-004"],
            )
        ],
    )

    fake = _SchemaFakeModel(
        {
            "JobProfile": [job],
            "CVParserOutput": [parsed_out],
            "CVDraft": [draft],
            "LLMFactVerdicts": [LLMFactVerdicts(verdicts=[])],
        }
    )
    app = create_app(settings_override=_test_settings(tmp_path), llm_client_override=fake)
    docx_bytes = _make_docx_bytes(
        [
            "Rohan Verma | rohan@example.invalid",
            "Backend Engineer | FinCore Systems | 2022 - Present",
            "Built REST APIs using FastAPI.",
        ]
    )
    jd = (
        "Backend Engineer. Requirements: Python and FastAPI REST APIs. "
        "Responsibilities: build microservices."
    )

    with TestClient(app) as client:
        r_b = client.post(
            "/api/v1/sessions",
            data={"jd_text": jd, "mode": "B"},
            files={
                "cv_file": (
                    "rohan.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert r_b.status_code == 201
        b_data = r_b.json()
        sid = b_data["session_id"]
        assert b_data["status"] == "PROFILE_REVIEW"
        assert b_data["baseline_ats"]["total_score"] == 100

        assert client.post(f"/api/v1/sessions/{sid}/confirm").status_code == 200
        r_gen = client.post(f"/api/v1/sessions/{sid}/generate", headers={"Idempotency-Key": "b-1"})
        assert r_gen.status_code == 201
        assert len(r_gen.json()["change_log"]) == 1
        assert client.get(f"/api/v1/sessions/{sid}/ats").status_code == 200
        assert client.get(f"/api/v1/sessions/{sid}/activity").status_code == 200
        assert len(client.get(f"/api/v1/sessions/{sid}/files").json()) == 2


def test_api_error_status_codes_and_rate_limit(tmp_path: Path) -> None:
    """API returns exact 400, 413, 415, 422, and 429 error envelopes."""
    job = JobProfile(target_role="Dev", requirements=[])
    fake = _SchemaFakeModel(
        {
            "JobProfile": [job, job],
            "InterviewStepOutput": [
                InterviewStepOutput(next_question_text="What tools did you use?"),
                InterviewStepOutput(next_question_text="What tools did you use?"),
            ],
        }
    )
    cfg = _test_settings(tmp_path, rate_limit_sessions_per_hour=10)
    app = create_app(settings_override=cfg, llm_client_override=fake)
    jd = (
        "Backend Engineer. Requirements: Python and FastAPI REST APIs. "
        "Responsibilities: build microservices."
    )

    with TestClient(app) as client:
        assert (
            client.post(
                "/api/v1/sessions",
                data={"jd_text": jd, "mode": "B"},
                files={"cv_file": ("cv.txt", b"Plain text", "text/plain")},
            ).status_code
            == 415
        )
        assert (
            client.post(
                "/api/v1/sessions",
                data={"jd_text": jd, "mode": "B"},
                files={
                    "cv_file": (
                        "big.pdf",
                        b"%PDF-1.4" + b"0" * (cfg.max_cv_bytes + 10),
                        "application/pdf",
                    )
                },
            ).status_code
            == 413
        )
        assert (
            client.post("/api/v1/sessions", data={"jd_text": "hi", "mode": "A"}).status_code
            == 400
        )
        assert client.post("/api/v1/sessions", data={"jd_text": jd, "mode": "B"}).status_code == 400
        assert client.post("/api/v1/sessions", data={"jd_text": jd, "mode": "Z"}).status_code == 422

    # Dedicated rate limit test (limit = 1 session/hour)
    rl_app = create_app(
        settings_override=_test_settings(tmp_path / "rl", rate_limit_sessions_per_hour=1),
        llm_client_override=_SchemaFakeModel(
            {
                "JobProfile": [job],
                "InterviewStepOutput": [
                    InterviewStepOutput(next_question_text="What did you build?")
                ],
            }
        ),
    )
    with TestClient(rl_app) as rl_client:
        assert (
            rl_client.post("/api/v1/sessions", data={"jd_text": jd, "mode": "A"}).status_code
            == 201
        )
        r_429 = rl_client.post("/api/v1/sessions", data={"jd_text": jd, "mode": "A"})
        assert r_429.status_code == 429
        assert r_429.json()["code"] == "RATE_LIMIT_EXCEEDED"
