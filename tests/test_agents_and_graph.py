"""Unit & graph tests for multi-agent routing, loop caps, planted fabrications, and ATS policy."""

import threading
from pathlib import Path
from typing import Any

from agents.base import LLMGateway
from agents.cv_parser import CVParserOutput, ExtractedCVFact
from agents.fact_checker import LLMFactVerdicts
from agents.interviewer import InterviewFactAddition, InterviewStepOutput
from config import Settings
from graph import build_cv_graph, resume_graph
from parsing.models import LocatedBlock, ParsedDocument
from schemas import (
    AnswerAction,
    CandidateProfile,
    ClaimVerdictStatus,
    CVBullet,
    CVDraft,
    ExperienceBlock,
    FactCategory,
    FactItem,
    FitTier,
    JobProfile,
    JobRequirement,
    PathMode,
    SessionStatus,
    SourceType,
)
from services.ats_scorer import score_ats_document
from services.verifier_locks import run_deterministic_locks


class _FakeStructuredModel:
    """Thread-safe deterministic test double matching responses by Pydantic schema."""

    def __init__(
        self,
        responses: list[Any],
        *,
        schema: Any | None = None,
        lock: Any | None = None,
    ) -> None:
        self._responses = responses if lock is not None else list(responses)
        self._schema = schema
        self._lock = lock or threading.Lock()

    def with_structured_output(
        self, schema: Any, include_raw: bool = False
    ) -> "_FakeStructuredModel":
        return _FakeStructuredModel(self._responses, schema=schema, lock=self._lock)

    def invoke(self, messages: Any) -> dict[str, Any]:
        with self._lock:
            if not self._responses:
                raise RuntimeError("Unexpected extra LLM call; scripted queue exhausted")
            if self._schema is not None:
                for idx, item in enumerate(self._responses):
                    if isinstance(item, self._schema):
                        resp = self._responses.pop(idx)
                        return {"parsed": resp, "raw": None}
            resp = self._responses.pop(0)
            return {"parsed": resp, "raw": None}


def _cfg(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'g.db'}",
        files_storage_dir=tmp_path / "gfiles",
        **overrides,
    )


def _sample_job() -> JobProfile:
    return JobProfile(
        target_role="Backend Python Engineer",
        seniority="Junior",
        requirements=[
            JobRequirement(
                req_id="R-01",
                text="Python and FastAPI",
                normalized_term="FastAPI",
                aliases=["fastapi"],
                priority="must_have",
                jd_span="Python and FastAPI",
            ),
            JobRequirement(
                req_id="R-02",
                text="Docker containerization",
                normalized_term="Docker",
                aliases=["docker"],
                priority="must_have",
                jd_span="Docker containerization",
            ),
        ],
        ats_keywords=["FastAPI", "Docker"],
    )


def test_deterministic_locks_reject_fake_numbers_cross_role_and_immutable_changes() -> None:
    """Fact-Checker deterministic layer catches planted metric, cross-role lie, and title change."""
    profile = CandidateProfile(
        full_name="Samira Patel",
        contact_line="samira@example.invalid",
        facts=[
            FactItem(
                fact_id="F-001",
                role_id="ROLE-1",
                category=FactCategory.EMPLOYER,
                raw_value="Northwind Logistics",
                normalized_value="northwind logistics",
                source_type=SourceType.CV_BLOCK,
                source_locator="cv:p1:b2",
                verbatim_excerpt="Northwind Logistics",
            ),
            FactItem(
                fact_id="F-002",
                role_id="ROLE-1",
                category=FactCategory.ROLE,
                raw_value="Junior Engineer",
                normalized_value="junior engineer",
                source_type=SourceType.CV_BLOCK,
                source_locator="cv:p1:b2",
                verbatim_excerpt="Junior Engineer",
            ),
            FactItem(
                fact_id="F-003",
                role_id="ROLE-1",
                category=FactCategory.DATE,
                raw_value="2023 - Present",
                normalized_value="2023 - present",
                source_type=SourceType.CV_BLOCK,
                source_locator="cv:p1:b2",
                verbatim_excerpt="2023 - Present",
            ),
            FactItem(
                fact_id="F-004",
                role_id="ROLE-1",
                category=FactCategory.ACHIEVEMENT,
                raw_value="Supported FastAPI migration",
                normalized_value="supported fastapi migration",
                source_type=SourceType.CV_BLOCK,
                source_locator="cv:p1:b3",
                verbatim_excerpt="Supported FastAPI migration",
            ),
            FactItem(
                fact_id="F-005",
                role_id="ROLE-2",
                category=FactCategory.METRIC,
                raw_value="Processed 500 daily orders",
                normalized_value="processed 500 daily orders",
                source_type=SourceType.CV_BLOCK,
                source_locator="cv:p1:b6",
                verbatim_excerpt="Processed 500 daily orders",
            ),
        ],
    )

    bad_draft = CVDraft(
        profile_revision=1,
        header_name="Samira Patel",
        contact_line="samira@example.invalid",
        summary="Backend engineer supporting FastAPI services.",
        summary_fact_ids=["F-004"],
        experiences=[
            ExperienceBlock(
                role_id="ROLE-1",
                employer="Northwind Logistics",
                title="Senior Staff Architect",  # Mutated immutable title!
                date_range="2023 - Present",
                bullets=[
                    CVBullet(
                        claim_id="C-001",
                        text="Supported FastAPI migration and cut latency by 45%",  # Invented 45%!
                        supporting_fact_ids=["F-004"],
                    ),
                    CVBullet(
                        claim_id="C-002",
                        text="Processed 500 daily orders",  # Stolen from ROLE-2!
                        supporting_fact_ids=["F-005"],
                    ),
                ],
            )
        ],
    )

    verdicts = run_deterministic_locks(draft=bad_draft, profile=profile, path=PathMode.PATH_B)
    vmap = {v.claim_id: v for v in verdicts}
    assert vmap["ROLE-1-TITLE"].verdict == ClaimVerdictStatus.IMMUTABLE_MISMATCH
    assert vmap["C-001"].verdict == ClaimVerdictStatus.UNSUPPORTED
    assert vmap["C-002"].verdict == ClaimVerdictStatus.MISATTRIBUTED


def test_path_a_graph_routing_cap_and_repair_prune_cycle(tmp_path: Path) -> None:
    """Path A interviews with cap=1, pauses at review, repairs/prunes fake claim, and scores."""
    cfg = _cfg(tmp_path, max_path_a_questions=1, max_writer_attempts=2)
    job = _sample_job()

    # Scripted responses:
    # 1. jd_analyzer -> job
    # 2. interviewer (first Q) -> asks Q1
    # 3. interviewer (after reply) -> extracts F-001, hits cap & stops
    # 4. writer #1 -> includes fake metric "30%"
    # 5. fact_checker #1 -> rejects C-001
    # 6. writer #2 -> still includes fake metric "30%" (tests prune fallback at cap!)
    # 7. fact_checker #2 -> rejects C-001
    # 8. prune_and_recheck -> prunes C-001, passes cleanly!
    fake = _FakeStructuredModel(
        [
            job,
            InterviewStepOutput(
                next_question_text="Which API frameworks have you built with?",
                why_it_matters="FastAPI is a core must-have.",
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
            CVDraft(
                profile_revision=1,
                header_name="Alex Rivera",
                contact_line="alex@example.invalid",
                summary="Python developer who built FastAPI endpoints.",
                summary_fact_ids=["F-001"],
                experiences=[
                    ExperienceBlock(
                        role_id="PROJ-1",
                        employer="Personal Project",
                        title="Backend Developer",
                        date_range="2026",
                        bullets=[
                            CVBullet(
                                claim_id="C-001",
                                text="Built two invoice endpoints in FastAPI and boosted speed 30%",
                                supporting_fact_ids=["F-001"],
                            ),
                            CVBullet(
                                claim_id="C-002",
                                text="Built two invoice endpoints in FastAPI",
                                supporting_fact_ids=["F-001"],
                            ),
                        ],
                    )
                ],
            ),
            LLMFactVerdicts(verdicts=[]),
            CVDraft(
                profile_revision=1,
                header_name="Alex Rivera",
                contact_line="alex@example.invalid",
                summary="Python developer who built FastAPI endpoints.",
                summary_fact_ids=["F-001"],
                experiences=[
                    ExperienceBlock(
                        role_id="PROJ-1",
                        employer="Personal Project",
                        title="Backend Developer",
                        date_range="2026",
                        bullets=[
                            CVBullet(
                                claim_id="C-001",
                                text="Built two invoice endpoints in FastAPI and boosted speed 30%",
                                supporting_fact_ids=["F-001"],
                            ),
                            CVBullet(
                                claim_id="C-002",
                                text="Built two invoice endpoints in FastAPI",
                                supporting_fact_ids=["F-001"],
                            ),
                        ],
                    )
                ],
            ),
            LLMFactVerdicts(verdicts=[]),
            LLMFactVerdicts(verdicts=[]),
        ]
    )
    gw = LLMGateway(cfg, client_override=fake)
    graph = build_cv_graph(settings=cfg, gateway=gw)
    thread_cfg = {"configurable": {"thread_id": "test-a-1"}}

    # Step 1: Start Path A -> pauses at Q1
    out1 = graph.invoke(
        {
            "session_id": "test-a-1",
            "path": PathMode.PATH_A,
            "raw_jd_text": "Backend Python Engineer with FastAPI and Docker.",
            "candidate_profile": CandidateProfile(
                full_name="Alex Rivera", contact_line="alex@example.invalid"
            ),
        },
        config=thread_cfg,
    )
    assert "__interrupt__" in out1
    assert out1["__interrupt__"][0].value["type"] == "interview_question"

    # Step 2: Answer Q1 -> reaches cap & pauses at profile_review
    out2 = resume_graph(
        graph,
        "test-a-1",
        {"answer": "I built two invoice endpoints in FastAPI", "action": AnswerAction.REPLY.value},
    )
    assert "__interrupt__" in out2
    assert out2["__interrupt__"][0].value["type"] == "profile_review"

    # Step 3: Confirm profile -> runs Writer x2 -> Checker x2 -> Prune -> ATS Scorer -> READY
    out3 = resume_graph(graph, "test-a-1", {"profile_revision": 1})
    assert out3["status"] == SessionStatus.READY
    assert out3["writer_attempts"] == 2
    assert out3["checker_attempts"] == 3
    bullets_left = out3["current_draft"].experiences[0].bullets
    assert len(bullets_left) == 1
    assert bullets_left[0].claim_id == "C-002"
    assert "30%" not in bullets_left[0].text
    assert out3["final_ats"].fit_tier == FitTier.MODERATE  # 1/2 must-haves (50%)


def test_path_b_parallel_no_gap_shortcut_skips_chat(tmp_path: Path) -> None:
    """Path B runs JD Analyzer || CV Parser and skips interview when 0 plausible gaps exist."""
    cfg = _cfg(tmp_path)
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
    parsed_cv = ParsedDocument(
        file_format="pdf",
        page_count=1,
        blocks=[
            LocatedBlock(locator="cv:p1:b1", text="Samira Patel | samira@example.invalid"),
            LocatedBlock(locator="cv:p1:b2", text="Backend Engineer at Acme (2023 - Present)"),
            LocatedBlock(locator="cv:p1:b3", text="Built REST APIs using FastAPI."),
        ],
    )
    fake = _FakeStructuredModel(
        [
            job,
            CVParserOutput(
                full_name="Samira Patel",
                contact_line="samira@example.invalid",
                facts=[
                    ExtractedCVFact(
                        role_id="ROLE-1",
                        category=FactCategory.EMPLOYER,
                        raw_value="Acme",
                        normalized_value="acme",
                        source_locator="cv:p1:b2",
                        verbatim_excerpt="Backend Engineer at Acme",
                    ),
                    ExtractedCVFact(
                        role_id="ROLE-1",
                        category=FactCategory.SKILL,
                        raw_value="FastAPI",
                        normalized_value="fastapi",
                        source_locator="cv:p1:b3",
                        verbatim_excerpt="Built REST APIs using FastAPI.",
                    ),
                ],
            ),
        ]
    )
    gw = LLMGateway(cfg, client_override=fake)
    graph = build_cv_graph(settings=cfg, gateway=gw)
    out = graph.invoke(
        {
            "session_id": "test-b-1",
            "path": PathMode.PATH_B,
            "raw_jd_text": "Backend Engineer with FastAPI.",
            "parsed_cv_doc": parsed_cv,
        },
        config={"configurable": {"thread_id": "test-b-1"}},
    )
    assert "__interrupt__" in out
    assert out["__interrupt__"][0].value["type"] == "profile_review"
    assert out["baseline_ats"].total_score == 100


def test_ats_scorer_handles_missing_must_haves_honestly() -> None:
    """JD with no reliable must-haves returns UNAVAILABLE score instead of fake 100."""
    job = JobProfile(target_role="Generalist", requirements=[])
    rep = score_ats_document(job_profile=job, text_body="Sample CV text", page_count=1)
    assert rep.score_available is False
    assert rep.total_score is None
    assert rep.fit_tier == FitTier.UNAVAILABLE
    assert rep.breakdown.structure_10 == 10.0
