"""Interviewer & Gap Strategist Agent (Agent 3)."""

import re
import uuid

from pydantic import Field

from agents.base import LLMGateway, load_prompt
from config import Settings
from guardrails import sandbox_untrusted_text
from schemas import (
    AnswerAction,
    CandidateProfile,
    ConflictRecord,
    FactCategory,
    FactItem,
    FactStatus,
    GapClassification,
    GapReport,
    InterviewQuestion,
    JobProfile,
    PathMode,
    SourceType,
    StrictModel,
)


class InterviewFactAddition(StrictModel):
    """Candidate fact extracted from the latest interview reply."""

    role_id: str | None = None
    category: FactCategory
    raw_value: str = Field(..., min_length=1, max_length=1000)
    normalized_value: str = Field(..., min_length=1, max_length=1000)
    verbatim_excerpt: str = Field(..., min_length=1, max_length=1000)
    is_denial: bool = False


class DetectedConflictOutput(StrictModel):
    """Contradiction raised when an interview answer conflicts with an immutable CV fact."""

    existing_fact_id: str
    field_name: str
    incoming_value: str


class InterviewStepOutput(StrictModel):
    """Structured output returned by the Interviewer per conversational turn."""

    extracted_facts: list[InterviewFactAddition] = Field(default_factory=list)
    detected_conflicts: list[DetectedConflictOutput] = Field(default_factory=list)
    should_stop: bool = False
    stop_reason: str | None = None
    next_question_text: str | None = None
    why_it_matters: str | None = None
    target_req_id: str | None = None
    target_role_id: str | None = None
    is_follow_up: bool = False


def _next_fact_id(profile: CandidateProfile) -> str:
    max_num = 0
    for f in profile.facts:
        m = re.match(r"^F-(\d+)$", f.fact_id)
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"F-{max_num + 1:03d}"


def _quote_in_answer(quote: str, answer: str) -> bool:
    q = re.sub(r"\s+", " ", quote).strip().lower()
    a = re.sub(r"\s+", " ", answer).strip().lower()
    if not q or not a:
        return False
    if q in a:
        return True
    tokens = [t for t in re.split(r"[^a-z0-9.+#]+", q) if t]
    return bool(tokens and all(t in a for t in tokens))


def run_interviewer_step(
    *,
    session_id: str,
    path: PathMode,
    job_profile: JobProfile,
    candidate_profile: CandidateProfile,
    gap_report: GapReport | None,
    interview_turns: int,
    max_questions: int,
    latest_answer: str | None,
    latest_action: AnswerAction | None,
    last_question: InterviewQuestion | None,
    gateway: LLMGateway,
    settings: Settings,
) -> tuple[CandidateProfile, InterviewQuestion | None, bool, dict[str, int]]:
    """Process any incoming user reply and produce the next question or stop signal.

    Returns `(updated_profile, next_question_or_none, should_stop, usage)`.
    """
    updated = candidate_profile.model_copy(deep=True)

    # Path B shortcut: skip chat entirely when zero plausible gaps remain and no chat started
    if path == PathMode.PATH_B and latest_answer is None and gap_report is not None:
        plausible = [
            e
            for e in gap_report.entries
            if e.classification
            in (GapClassification.MISSING_PLAUSIBLE, GapClassification.TRANSFERABLE_ONLY)
            and e.priority == "must_have"
        ]
        if not plausible:
            return updated, None, True, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    # Explicit user finish
    if latest_action == AnswerAction.FINISH:
        return updated, None, True, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    # Explicit denial button ("I don't have this") on the targeted requirement
    if latest_action == AnswerAction.DENY and last_question and last_question.target_req_id:
        req = next(
            (r for r in job_profile.requirements if r.req_id == last_question.target_req_id),
            None,
        )
        if req is not None:
            updated.facts.append(
                FactItem(
                    fact_id=_next_fact_id(updated),
                    role_id=last_question.target_role_id,
                    category=FactCategory.SKILL,
                    raw_value=req.normalized_term,
                    normalized_value=req.normalized_term.lower(),
                    status=FactStatus.DENIED,
                    source_type=SourceType.INTERVIEW_ANSWER,
                    source_locator=f"chat:turn_{interview_turns}",
                    verbatim_excerpt=f"User indicated no experience with {req.normalized_term}.",
                )
            )

    # Enforce hard question cap BEFORE invoking LLM for another question
    if interview_turns >= max_questions and latest_answer is None:
        return updated, None, True, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    system_prompt = load_prompt("interviewer_v1.txt")
    facts_summary = "\n".join(
        f"- {f.fact_id} [{f.status.value}] ({f.category.value}, role={f.role_id}): {f.raw_value}"
        for f in updated.facts
    ) or "(none yet)"

    gap_summary = "N/A (Path A scratch interview)"
    if gap_report is not None:
        gap_summary = "\n".join(
            f"- {g.req_id} [{g.priority}] {g.classification.value}: {g.requirement_text}"
            for g in gap_report.entries
        )

    reply_block = "(no reply yet; generate first question)"
    if latest_answer is not None:
        reply_block = sandbox_untrusted_text("untrusted_user_reply", latest_answer)

    reqs_compact = "\n".join(
        f"- {r.req_id} [{r.priority}]: {r.text}" for r in job_profile.requirements
    )
    user_prompt = (
        f"Path: {path.value}\n"
        f"Questions already asked: {interview_turns} / {max_questions}\n\n"
        f"Target Job ({job_profile.target_role}):\n"
        f"{sandbox_untrusted_text('untrusted_jd', reqs_compact)}\n\n"
        f"Current Candidate Facts:\n{facts_summary}\n\n"
        f"Path B Gap Analysis:\n{gap_summary}\n\n"
        f"Last Question Asked: {last_question.question_text if last_question else 'None'}\n"
        f"Latest User Reply (turn {interview_turns}):\n{reply_block}\n\n"
        "Extract any verified facts/denials/conflicts from the latest reply (if any), and "
        "either set `should_stop=true` (especially if questions_asked >= max_questions) "
        "or generate the next single targeted question."
    )

    step, usage = gateway.invoke_structured(
        session_id=session_id,
        agent_name="interviewer",
        model_name=settings.llm_model_main,
        temperature=0.2,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=InterviewStepOutput,
    )

    # Persist extracted facts only when quote-verified against the user's actual reply
    if latest_answer and latest_action == AnswerAction.REPLY:
        for add in step.extracted_facts:
            if not _quote_in_answer(add.verbatim_excerpt, latest_answer):
                continue
            updated.facts.append(
                FactItem(
                    fact_id=_next_fact_id(updated),
                    role_id=add.role_id,
                    category=add.category,
                    raw_value=add.raw_value.strip(),
                    normalized_value=add.normalized_value.strip().lower(),
                    status=FactStatus.DENIED if add.is_denial else FactStatus.CONFIRMED,
                    source_type=SourceType.INTERVIEW_ANSWER,
                    source_locator=f"chat:turn_{max(interview_turns, 1)}",
                    verbatim_excerpt=add.verbatim_excerpt.strip(),
                )
            )

        existing_map = {f.fact_id: f for f in updated.facts}
        for conf in step.detected_conflicts:
            existing = existing_map.get(conf.existing_fact_id)
            if existing is not None:
                updated.conflicts.append(
                    ConflictRecord(
                        conflict_id=f"CONF-{uuid.uuid4().hex[:6]}",
                        field_name=conf.field_name,
                        existing_fact_id=existing.fact_id,
                        existing_value=existing.raw_value,
                        incoming_value=conf.incoming_value,
                        incoming_source=f"chat:turn_{max(interview_turns, 1)}",
                    )
                )

    # Hard cap check: never emit question #(max_questions + 1)
    if step.should_stop or interview_turns >= max_questions or not step.next_question_text:
        return updated, None, True, usage

    next_q = InterviewQuestion(
        turn_id=f"turn-{interview_turns + 1}-{uuid.uuid4().hex[:6]}",
        question_number=interview_turns + 1,
        max_questions=max_questions,
        target_req_id=step.target_req_id,
        target_role_id=step.target_role_id,
        question_text=step.next_question_text.strip(),
        why_it_matters=(
            step.why_it_matters or "Helps tailor your CV accurately to the role."
        ).strip(),
        is_follow_up=step.is_follow_up,
    )
    return updated, next_q, False, usage
