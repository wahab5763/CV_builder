"""LangGraph StateGraph orchestrator uniting Path A and Path B into one shared pipeline.

Features:
- Conditional entry routing (Path A scratch vs Path B optimize).
- Parallel Path B fan-out (`analyze_jd` || `parse_cv`) before `gap_analysis`.
- Native LangGraph `interrupt()` for multi-turn HITL interviewing and Profile Review gate.
- Strictly bounded loops: interview turns (12 A / 6 B) & Writer <-> Fact-Checker (3/4 max).
- Deterministic prune-and-recheck fallback on retry exhaustion (never ships unverified text).
"""

import operator
import time
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agents.base import LLMGateway
from agents.cv_parser import run_cv_parser
from agents.fact_checker import run_fact_checker
from agents.interviewer import run_interviewer_step
from agents.jd_analyzer import run_jd_analyzer
from agents.writer import run_cv_writer
from config import Settings
from parsing.models import ParsedDocument
from schemas import (
    AgentActivityItem,
    AnswerAction,
    ATSReport,
    CandidateProfile,
    CVDraft,
    FactCheckReport,
    GapReport,
    InterviewQuestion,
    JobProfile,
    PathMode,
    SessionStatus,
)
from services.ats_scorer import draft_to_plain_text, score_ats_document
from services.gap_engine import compute_gap_report
from services.verifier_locks import prune_optional_rejected_claims


class CVGraphState(TypedDict, total=False):
    """Shared typed graph state persisted across turns by the LangGraph checkpointer."""

    session_id: str
    path: PathMode
    status: SessionStatus
    profile_revision: int
    raw_jd_text: str
    parsed_cv_doc: ParsedDocument | None
    job_profile: JobProfile | None
    candidate_profile: CandidateProfile
    gap_report: GapReport | None
    baseline_ats: ATSReport | None
    interview_turns: int
    max_questions: int
    pending_question: InterviewQuestion | None
    latest_answer: str | None
    latest_action: AnswerAction | None
    interview_done: bool
    profile_confirmed: bool
    writer_attempts: int
    checker_attempts: int
    current_draft: CVDraft | None
    latest_fact_report: FactCheckReport | None
    final_ats: ATSReport | None
    blocked_reason: str | None
    activity_log: Annotated[list[AgentActivityItem], operator.add]
    fact_check_history: Annotated[list[FactCheckReport], operator.add]


def build_cv_graph(
    *,
    settings: Settings,
    gateway: LLMGateway,
    checkpointer: Any | None = None,
) -> Any:
    """Compile the unified dual-path LangGraph StateGraph."""

    def route_entry(state: CVGraphState) -> str:
        return "path_b_parallel" if state["path"] == PathMode.PATH_B else "analyze_jd_only"

    def analyze_jd_only(state: CVGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        job_profile, _ = run_jd_analyzer(
            session_id=state["session_id"],
            jd_text=state["raw_jd_text"],
            gateway=gateway,
            settings=settings,
        )
        ms = int((time.perf_counter() - started) * 1000)
        return {
            "status": SessionStatus.INTERVIEWING,
            "job_profile": job_profile,
            "max_questions": settings.max_path_a_questions,
            "activity_log": [
                AgentActivityItem(
                    step_index=1,
                    agent_name="jd_analyzer",
                    status="completed",
                    decision_summary=(
                        f"Parsed role '{job_profile.target_role}' with "
                        f"{len(job_profile.requirements)} requirements."
                    ),
                    latency_ms=ms,
                )
            ],
        }

    def analyze_jd_b(state: CVGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        job_profile, _ = run_jd_analyzer(
            session_id=state["session_id"],
            jd_text=state["raw_jd_text"],
            gateway=gateway,
            settings=settings,
        )
        ms = int((time.perf_counter() - started) * 1000)
        return {
            "job_profile": job_profile,
            "max_questions": settings.max_path_b_questions,
            "activity_log": [
                AgentActivityItem(
                    step_index=1,
                    agent_name="jd_analyzer",
                    status="completed",
                    decision_summary=f"Extracted {len(job_profile.requirements)} JD requirements.",
                    latency_ms=ms,
                )
            ],
        }

    def parse_cv_b(state: CVGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        parsed_doc = state.get("parsed_cv_doc")
        assert parsed_doc is not None, "Path B requires parsed_cv_doc."
        profile, _ = run_cv_parser(
            session_id=state["session_id"],
            parsed_doc=parsed_doc,
            gateway=gateway,
            settings=settings,
        )
        ms = int((time.perf_counter() - started) * 1000)
        return {
            "candidate_profile": profile,
            "activity_log": [
                AgentActivityItem(
                    step_index=1,
                    agent_name="cv_parser",
                    status="completed",
                    decision_summary=f"Extracted {len(profile.facts)} verified CV facts.",
                    latency_ms=ms,
                )
            ],
        }

    def gap_analysis_node(state: CVGraphState) -> dict[str, Any]:
        job_profile = state["job_profile"]
        candidate_profile = state["candidate_profile"]
        parsed_doc = state.get("parsed_cv_doc")
        assert job_profile is not None

        gap_report = compute_gap_report(
            job_profile,
            candidate_profile,
            reading_order_warnings=parsed_doc.warnings if parsed_doc else [],
        )
        is_two_col = any(
            "two-column" in w.lower() for w in (parsed_doc.warnings if parsed_doc else [])
        )
        baseline_ats = score_ats_document(
            job_profile=job_profile,
            text_body=parsed_doc.plain_text if parsed_doc else "",
            page_count=parsed_doc.page_count if parsed_doc else 1,
            has_contact_block=bool(candidate_profile.contact_line or candidate_profile.full_name),
            is_single_column=not is_two_col,
            candidate_profile=candidate_profile,
        )
        return {
            "status": SessionStatus.INTERVIEWING,
            "gap_report": gap_report,
            "baseline_ats": baseline_ats,
            "activity_log": [
                AgentActivityItem(
                    step_index=2,
                    agent_name="gap_engine",
                    status="completed",
                    decision_summary=(
                        f"Baseline ATS={baseline_ats.total_score}; "
                        f"plausible gaps={len(gap_report.plausible_gaps())}."
                    ),
                )
            ],
        }

    def interview_plan_node(state: CVGraphState) -> dict[str, Any]:
        """Extract facts from any incoming reply and plan next question (never calls interrupt)."""
        started = time.perf_counter()
        profile = state.get("candidate_profile") or CandidateProfile()
        job_profile = state["job_profile"]
        assert job_profile is not None
        turns = state.get("interview_turns", 0)
        max_q = state.get("max_questions", settings.max_path_a_questions)

        updated_profile, next_q, should_stop, _ = run_interviewer_step(
            session_id=state["session_id"],
            path=state["path"],
            job_profile=job_profile,
            candidate_profile=profile,
            gap_report=state.get("gap_report"),
            interview_turns=turns,
            max_questions=max_q,
            latest_answer=state.get("latest_answer"),
            latest_action=state.get("latest_action"),
            last_question=state.get("pending_question"),
            gateway=gateway,
            settings=settings,
        )
        ms = int((time.perf_counter() - started) * 1000)

        if should_stop or next_q is None:
            return {
                "status": SessionStatus.PROFILE_REVIEW,
                "candidate_profile": updated_profile,
                "pending_question": None,
                "interview_done": True,
                "latest_answer": None,
                "latest_action": None,
                "activity_log": [
                    AgentActivityItem(
                        step_index=3 + turns,
                        agent_name="interviewer",
                        status="completed",
                        decision_summary=f"Interview completed after {turns} questions.",
                        latency_ms=ms,
                    )
                ],
            }

        return {
            "candidate_profile": updated_profile,
            "pending_question": next_q,
            "interview_done": False,
            "latest_answer": None,
            "latest_action": None,
            "activity_log": [
                AgentActivityItem(
                    step_index=3 + turns,
                    agent_name="interviewer",
                    status="completed",
                    decision_summary=f"Asked Q{next_q.question_number}/{max_q}.",
                    latency_ms=ms,
                )
            ],
        }

    def wait_for_answer_node(state: CVGraphState) -> dict[str, Any]:
        """Pure HITL pause node: awaits user answer via LangGraph interrupt() without LLM calls."""
        pending_q = state["pending_question"]
        assert pending_q is not None
        turns = state.get("interview_turns", 0)
        resume_payload = interrupt(
            {
                "type": "interview_question",
                "question": pending_q.model_dump(),
            }
        )
        answer_text = str(resume_payload.get("answer", ""))
        action_raw = resume_payload.get("action", AnswerAction.REPLY.value)
        return {
            "interview_turns": turns + 1,
            "latest_answer": answer_text,
            "latest_action": AnswerAction(action_raw),
        }

    def route_after_interview(state: CVGraphState) -> str:
        return "profile_review" if state.get("interview_done") else "wait_for_answer"

    def profile_review_node(state: CVGraphState) -> dict[str, Any]:
        """Pause at Profile Review until user explicitly confirms/edits facts."""
        resume_payload = interrupt(
            {
                "type": "profile_review",
                "revision": state.get("profile_revision", 1),
            }
        )
        confirmed_profile = resume_payload.get("candidate_profile")
        rev = int(resume_payload.get("profile_revision", state.get("profile_revision", 1)))
        update: dict[str, Any] = {
            "status": SessionStatus.GENERATING,
            "profile_confirmed": True,
            "profile_revision": rev,
        }
        if confirmed_profile is not None:
            update["candidate_profile"] = (
                confirmed_profile
                if isinstance(confirmed_profile, CandidateProfile)
                else CandidateProfile.model_validate(confirmed_profile)
            )
        return update

    def writer_node(state: CVGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        attempt = state.get("writer_attempts", 0) + 1
        job_profile = state["job_profile"]
        assert job_profile is not None
        draft, _ = run_cv_writer(
            session_id=state["session_id"],
            path=state["path"],
            job_profile=job_profile,
            candidate_profile=state["candidate_profile"],
            profile_revision=state.get("profile_revision", 1),
            previous_rejection=state.get("latest_fact_report"),
            gateway=gateway,
            settings=settings,
        )
        ms = int((time.perf_counter() - started) * 1000)
        return {
            "status": SessionStatus.VERIFYING,
            "writer_attempts": attempt,
            "current_draft": draft,
            "activity_log": [
                AgentActivityItem(
                    step_index=20 + attempt,
                    agent_name="cv_writer",
                    status="completed",
                    decision_summary=f"Generated CVDraft attempt {attempt}.",
                    attempt=attempt,
                    latency_ms=ms,
                )
            ],
        }

    def fact_checker_node(state: CVGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        attempt = state.get("checker_attempts", 0) + 1
        draft = state["current_draft"]
        assert draft is not None
        report, _ = run_fact_checker(
            session_id=state["session_id"],
            attempt=attempt,
            path=state["path"],
            draft=draft,
            profile=state["candidate_profile"],
            gateway=gateway,
            settings=settings,
        )
        ms = int((time.perf_counter() - started) * 1000)
        act_status = "completed" if report.passed else "rejected"
        return {
            "checker_attempts": attempt,
            "latest_fact_report": report,
            "fact_check_history": [report],
            "activity_log": [
                AgentActivityItem(
                    step_index=30 + attempt,
                    agent_name="fact_checker",
                    status=act_status,
                    decision_summary=(
                        f"Attempt {attempt}: "
                        f"{'PASSED' if report.passed else f'REJECTED {report.rejected_count}'}"
                    ),
                    attempt=attempt,
                    latency_ms=ms,
                )
            ],
        }

    def route_after_checker(state: CVGraphState) -> str:
        report = state.get("latest_fact_report")
        if report and report.passed:
            return "score_ats"
        if report and report.blocked_reason:
            # Non-optional immutable or summary failure at limit -> check if writer can fix
            if state.get("writer_attempts", 0) < settings.max_writer_attempts:
                return "writer"
            return "block_export"
        if state.get("writer_attempts", 0) < settings.max_writer_attempts:
            return "writer"
        return "prune_and_recheck"

    def prune_and_recheck_node(state: CVGraphState) -> dict[str, Any]:
        draft = state["current_draft"]
        report = state["latest_fact_report"]
        assert draft is not None and report is not None
        pruned_draft, pruned_items = prune_optional_rejected_claims(draft, report)
        attempt = state.get("checker_attempts", 0) + 1
        final_report, _ = run_fact_checker(
            session_id=state["session_id"],
            attempt=attempt,
            path=state["path"],
            draft=pruned_draft,
            profile=state["candidate_profile"],
            gateway=gateway,
            settings=settings,
        )
        if not final_report.passed:
            return {
                "status": SessionStatus.FAILED,
                "checker_attempts": attempt,
                "latest_fact_report": final_report,
                "fact_check_history": [final_report],
                "blocked_reason": (
                    final_report.blocked_reason
                    or "Failed final verification after pruning."
                ),
                "activity_log": [
                    AgentActivityItem(
                        step_index=40,
                        agent_name="fact_checker",
                        status="blocked",
                        decision_summary="Blocked export: unsafe claims remained after prune pass.",
                        attempt=attempt,
                    )
                ],
            }
        return {
            "current_draft": pruned_draft,
            "checker_attempts": attempt,
            "latest_fact_report": final_report,
            "fact_check_history": [final_report],
            "activity_log": [
                AgentActivityItem(
                    step_index=40,
                    agent_name="controller_prune",
                    status="pruned",
                    decision_summary=(
                        f"Pruned {len(pruned_items)} unverified optional claim(s); "
                        "final check passed."
                    ),
                    attempt=attempt,
                )
            ],
        }

    def route_after_prune(state: CVGraphState) -> str:
        return "block_export" if state.get("blocked_reason") else "score_ats"

    def block_export_node(state: CVGraphState) -> dict[str, Any]:
        return {
            "status": SessionStatus.FAILED,
            "blocked_reason": state.get("blocked_reason") or "Verification failed; export blocked.",
        }

    def score_ats_node(state: CVGraphState) -> dict[str, Any]:
        draft = state["current_draft"]
        job_profile = state["job_profile"]
        assert draft is not None and job_profile is not None
        plain = draft_to_plain_text(draft)
        ats = score_ats_document(
            job_profile=job_profile,
            text_body=plain,
            page_count=1 if len(plain) < 3500 else 2,
            has_contact_block=bool(draft.contact_line),
            has_standard_headings=True,
            is_selectable_text=True,
            is_single_column=True,
            candidate_profile=state["candidate_profile"],
        )
        return {
            "status": SessionStatus.READY,
            "final_ats": ats,
            "activity_log": [
                AgentActivityItem(
                    step_index=50,
                    agent_name="ats_scorer",
                    status="completed",
                    decision_summary=f"Final ATS={ats.total_score} ({ats.fit_tier.value}).",
                )
            ],
        }

    builder = StateGraph(CVGraphState)
    builder.add_node("analyze_jd_only", analyze_jd_only)
    builder.add_node("path_b_parallel", lambda s: {})
    builder.add_node("analyze_jd_b", analyze_jd_b)
    builder.add_node("parse_cv_b", parse_cv_b)
    builder.add_node("gap_analysis", gap_analysis_node)
    builder.add_node("interview_step", interview_plan_node)
    builder.add_node("wait_for_answer", wait_for_answer_node)
    builder.add_node("profile_review", profile_review_node)
    builder.add_node("writer", writer_node)
    builder.add_node("fact_checker", fact_checker_node)
    builder.add_node("prune_and_recheck", prune_and_recheck_node)
    builder.add_node("block_export", block_export_node)
    builder.add_node("score_ats", score_ats_node)

    builder.add_conditional_edges(
        START,
        route_entry,
        {
            "analyze_jd_only": "analyze_jd_only",
            "path_b_parallel": "path_b_parallel",
        },
    )
    builder.add_edge("analyze_jd_only", "interview_step")

    # True parallel fan-out for Path B (JD Analyzer || CV Parser) -> Gap Analysis barrier
    builder.add_edge("path_b_parallel", "analyze_jd_b")
    builder.add_edge("path_b_parallel", "parse_cv_b")
    builder.add_edge(["analyze_jd_b", "parse_cv_b"], "gap_analysis")
    builder.add_edge("gap_analysis", "interview_step")

    builder.add_conditional_edges(
        "interview_step",
        route_after_interview,
        {
            "wait_for_answer": "wait_for_answer",
            "profile_review": "profile_review",
        },
    )
    builder.add_edge("wait_for_answer", "interview_step")
    builder.add_edge("profile_review", "writer")
    builder.add_edge("writer", "fact_checker")
    builder.add_conditional_edges(
        "fact_checker",
        route_after_checker,
        {
            "writer": "writer",
            "prune_and_recheck": "prune_and_recheck",
            "block_export": "block_export",
            "score_ats": "score_ats",
        },
    )
    builder.add_conditional_edges(
        "prune_and_recheck",
        route_after_prune,
        {
            "block_export": "block_export",
            "score_ats": "score_ats",
        },
    )
    builder.add_edge("block_export", END)
    builder.add_edge("score_ats", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


def resume_graph(graph: Any, thread_id: str, payload: dict[str, Any]) -> Any:
    """Resume a paused LangGraph execution thread by thread_id."""
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(Command(resume=payload), config=config)
