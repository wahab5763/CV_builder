"""Tests for the 15 frozen golden cases, simulated candidate, and single-agent baseline."""

import json
from pathlib import Path
from typing import Any

from agents.base import LLMGateway
from baseline.single_agent import SingleAgentBundle, run_single_agent_baseline
from config import Settings
from evals.sim_user import SimulatedReply, generate_simulated_candidate_reply
from schemas import (
    AnswerAction,
    CVBullet,
    CVDraft,
    ExperienceBlock,
    FactCategory,
    FactItem,
    InterviewQuestion,
    JobProfile,
    JobRequirement,
    PathMode,
    SourceType,
)


class _SingleFake:
    def __init__(self, response: Any) -> None:
        self._resp = response

    def with_structured_output(self, schema: Any, include_raw: bool = False) -> "_SingleFake":
        return self

    def invoke(self, messages: Any) -> dict[str, Any]:
        return {"parsed": self._resp, "raw": None}


def test_frozen_golden_set_has_15_synthetic_cases() -> None:
    """Golden set contains >=7 Path A and >=8 Path B cases using synthetic data only."""
    path = Path("evals/golden_set/cases.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) == 15
    assert sum(1 for c in cases if c["path"] == "A") == 7
    assert sum(1 for c in cases if c["path"] == "B") == 8
    ids = {c["case_id"] for c in cases}
    assert len(ids) == 15
    for c in cases:
        assert c["must_have_labels"]
        assert c["prohibited_inferences"]
        blob = json.dumps(c)
        assert "@gmail.com" not in blob and "@yahoo.com" not in blob


def test_simulated_candidate_and_single_agent_baseline(tmp_path: Path) -> None:
    """Simulated user and single-agent baseline produce valid structured outputs."""
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'e.db'}",
        files_storage_dir=tmp_path / "efiles",
    )
    q = InterviewQuestion(
        turn_id="turn-1",
        question_number=1,
        max_questions=12,
        question_text="Have you deployed this app with Docker?",
        why_it_matters="Docker is listed as required.",
    )
    sim_gw = LLMGateway(
        cfg,
        client_override=_SingleFake(
            SimulatedReply(action="deny", answer="No, another teammate handled Docker.")
        ),
    )
    reply, _ = generate_simulated_candidate_reply(
        session_id="eval-sim-1",
        question=q,
        candidate_sheet={"full_name": "Jordan Blake", "facts": ["No Docker experience."]},
        gateway=sim_gw,
        settings=cfg,
    )
    assert reply.as_answer_action() == AnswerAction.DENY

    bundle = SingleAgentBundle(
        job_profile=JobProfile(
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
        ),
        extracted_facts=[
            FactItem(
                fact_id="F-001",
                role_id="PROJ-1",
                category=FactCategory.ACHIEVEMENT,
                raw_value="Built two FastAPI endpoints",
                normalized_value="built two fastapi endpoints",
                source_type=SourceType.INTERVIEW_ANSWER,
                source_locator="chat:turn_1",
                verbatim_excerpt="Built two FastAPI endpoints",
            )
        ],
        cv_draft=CVDraft(
            profile_revision=1,
            header_name="Jordan Blake",
            contact_line="jordan.blake@example.invalid",
            summary="Python backend developer experienced with FastAPI.",
            summary_fact_ids=["F-001"],
            experiences=[
                ExperienceBlock(
                    role_id="PROJ-1",
                    employer="Project",
                    title="Developer",
                    date_range="2026",
                    bullets=[
                        CVBullet(
                            claim_id="C-001",
                            text="Built two FastAPI endpoints",
                            supporting_fact_ids=["F-001"],
                        )
                    ],
                )
            ],
        ),
    )
    base_gw = LLMGateway(cfg, client_override=_SingleFake(bundle))
    out_bundle, profile, ats, _ = run_single_agent_baseline(
        session_id="base-1",
        path=PathMode.PATH_A,
        jd_text="Backend Python Developer with FastAPI.",
        cv_text=None,
        qa_transcript=[("What did you build?", "Built two FastAPI endpoints")],
        full_name="Jordan Blake",
        contact_line="jordan.blake@example.invalid",
        gateway=base_gw,
        settings=cfg,
    )
    assert out_bundle.cv_draft.header_name == "Jordan Blake"
    assert len(profile.facts) == 1
    assert ats.total_score == 100
