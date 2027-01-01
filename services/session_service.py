"""Authoritative application service orchestrating multi-turn CV sessions.

Keeps all business logic, concurrency locks, parallel Path B execution, HITL turns,
revision invalidation, verification loops, and file artifact lifecycle out of `main.py`.
"""

import hashlib
import hmac
import json
import secrets
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agents.base import LLMGateway
from agents.cv_parser import run_cv_parser
from agents.fact_checker import run_fact_checker
from agents.interviewer import run_interviewer_step
from agents.jd_analyzer import run_jd_analyzer
from agents.writer import run_cv_writer
from config import Settings
from guardrails import (
    BadInputError,
    validate_chat_answer,
    validate_jd_input,
    validate_output_safety,
)
from parsing.extractor import parse_uploaded_cv
from rendering.bundle import export_verified_bundle
from schemas import (
    AgentActivityItem,
    AnswerAction,
    AnswerSubmission,
    ATSReport,
    FactCheckReport,
    FactItem,
    FactStatus,
    FileArtifactMeta,
    PathMode,
    ProfileEditPatch,
    SessionState,
    SessionStatus,
    SessionSummaryResponse,
    SourceType,
)
from services.ats_scorer import draft_to_plain_text, score_ats_document
from services.gap_engine import compute_gap_report
from services.verifier_locks import prune_optional_rejected_claims
from storage.base import ConflictError, NotFoundError, SessionRepository
from telemetry.tracing import TracingClient


def hash_owner_token(raw_token: str, settings: Settings) -> str:
    """Compute keyed SHA-256 HMAC of owner cookie token (never store raw tokens)."""
    secret = settings.session_signing_secret.get_secret_value().encode("utf-8")
    return hmac.new(secret, raw_token.encode("utf-8"), hashlib.sha256).hexdigest()


def generate_owner_token() -> str:
    """Generate a high-entropy cryptographic random owner cookie token."""
    return secrets.token_urlsafe(32)


def _next_action_for_state(state: SessionState) -> str:
    if state.status == SessionStatus.INTERVIEWING and state.pending_question:
        return "answer_question"
    if state.status == SessionStatus.PROFILE_REVIEW:
        return "review_and_confirm_profile"
    if state.status == SessionStatus.PROFILE_CONFIRMED:
        return "generate_cv"
    if state.status == SessionStatus.READY:
        return "download_files"
    if state.status == SessionStatus.FAILED:
        return "review_failure_and_retry"
    return "wait"


def to_summary_response(state: SessionState) -> SessionSummaryResponse:
    """Project internal SessionState to a safe API response without secrets."""
    return SessionSummaryResponse(
        session_id=state.session_id,
        path=state.path,
        status=state.status,
        revision=state.revision,
        confirmed_revision=state.confirmed_revision,
        interview_turns=state.interview_turns,
        job_profile=state.job_profile,
        gap_report=state.gap_report,
        pending_question=state.pending_question,
        candidate_profile=state.candidate_profile,
        baseline_ats=state.baseline_ats,
        final_ats=state.final_ats,
        change_log=state.approved_draft.change_log if state.approved_draft else [],
        activity_log=state.activity_log,
        artifacts=state.artifacts,
        next_action=_next_action_for_state(state),
    )


class SessionService:
    """Coordinates persistence, agents, rendering, and guardrails per session."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: SessionRepository,
        gateway: LLMGateway,
        tracer: TracingClient,
    ) -> None:
        self._settings = settings
        self._store = store
        self._gateway = gateway
        self._tracer = tracer

    def create_session(
        self,
        *,
        owner_token_hash: str,
        jd_text: str,
        mode: PathMode | None = None,
        cv_filename: str | None = None,
        cv_content_type: str | None = None,
        cv_bytes: bytes | None = None,
    ) -> SessionSummaryResponse:
        """Validate JD & optional CV, route Path A or B, and persist initial state."""
        cleaned_jd = validate_jd_input(jd_text, self._settings)
        has_cv = cv_bytes is not None and len(cv_bytes) > 0

        if mode == PathMode.PATH_B and not has_cv:
            raise BadInputError(
                "Path B (Optimize) requires an uploaded PDF or DOCX CV.", field="cv_file"
            )
        if mode == PathMode.PATH_A and has_cv:
            raise BadInputError(
                "Path A (Build from Scratch) does not accept a CV upload.", field="cv_file"
            )

        resolved_path = PathMode.PATH_B if has_cv else PathMode.PATH_A
        session_id = f"sess_{uuid.uuid4().hex[:14]}"
        now = datetime.now(UTC)
        expires_at = now + timedelta(hours=self._settings.session_ttl_hours)

        state = SessionState(
            session_id=session_id,
            owner_token_hash=owner_token_hash,
            path=resolved_path,
            status=SessionStatus.ANALYZING,
            raw_jd_text=cleaned_jd,
            created_at=now,
            updated_at=now,
            expires_at=expires_at,
        )

        with self._tracer.span(
            session_id=session_id,
            name="create_session",
            metadata={"path": resolved_path.value},
        ):
            if resolved_path == PathMode.PATH_A:
                job_profile, _ = run_jd_analyzer(
                    session_id=session_id,
                    jd_text=cleaned_jd,
                    gateway=self._gateway,
                    settings=self._settings,
                )
                state.job_profile = job_profile
                state.activity_log.append(
                    AgentActivityItem(
                        step_index=1,
                        agent_name="jd_analyzer",
                        status="completed",
                        decision_summary=(
                            f"Parsed '{job_profile.target_role}' "
                            f"({len(job_profile.requirements)} requirements)."
                        ),
                    )
                )
                profile, next_q, should_stop, _ = run_interviewer_step(
                    session_id=session_id,
                    path=PathMode.PATH_A,
                    job_profile=job_profile,
                    candidate_profile=state.candidate_profile,
                    gap_report=None,
                    interview_turns=0,
                    max_questions=self._settings.max_path_a_questions,
                    latest_answer=None,
                    latest_action=None,
                    last_question=None,
                    gateway=self._gateway,
                    settings=self._settings,
                )
                state.candidate_profile = profile
                state.pending_question = next_q
                state.status = (
                    SessionStatus.PROFILE_REVIEW
                    if (should_stop or next_q is None)
                    else SessionStatus.INTERVIEWING
                )
                if next_q:
                    state.activity_log.append(
                        AgentActivityItem(
                            step_index=2,
                            agent_name="interviewer",
                            status="completed",
                            decision_summary=f"Prepared Q1/{self._settings.max_path_a_questions}.",
                        )
                    )
            else:
                assert cv_bytes is not None
                parsed_doc = parse_uploaded_cv(
                    filename=cv_filename or "cv.pdf",
                    content_type=cv_content_type,
                    raw_bytes=cv_bytes,
                    settings=self._settings,
                )
                state.raw_cv_text = parsed_doc.plain_text

                # Parallel Path B fan-out: Analyze JD || Parse CV (JD-blind)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f_jd = pool.submit(
                        run_jd_analyzer,
                        session_id=session_id,
                        jd_text=cleaned_jd,
                        gateway=self._gateway,
                        settings=self._settings,
                    )
                    f_cv = pool.submit(
                        run_cv_parser,
                        session_id=session_id,
                        parsed_doc=parsed_doc,
                        gateway=self._gateway,
                        settings=self._settings,
                    )
                    job_profile, _ = f_jd.result()
                    candidate_profile, _ = f_cv.result()

                state.job_profile = job_profile
                state.candidate_profile = candidate_profile
                state.activity_log.extend(
                    [
                        AgentActivityItem(
                            step_index=1,
                            agent_name="jd_analyzer",
                            status="completed",
                            decision_summary=f"Extracted {len(job_profile.requirements)} JD reqs.",
                        ),
                        AgentActivityItem(
                            step_index=1,
                            agent_name="cv_parser",
                            status="completed",
                            decision_summary=f"Extracted {len(candidate_profile.facts)} CV facts.",
                        ),
                    ]
                )

                gap_report = compute_gap_report(
                    job_profile,
                    candidate_profile,
                    reading_order_warnings=parsed_doc.warnings,
                )
                is_two_col = any("two-column" in w.lower() for w in parsed_doc.warnings)
                baseline_ats = score_ats_document(
                    job_profile=job_profile,
                    text_body=parsed_doc.plain_text,
                    page_count=parsed_doc.page_count,
                    has_contact_block=bool(
                        candidate_profile.contact_line or candidate_profile.full_name
                    ),
                    is_single_column=not is_two_col,
                    candidate_profile=candidate_profile,
                )
                state.gap_report = gap_report
                state.baseline_ats = baseline_ats
                state.activity_log.append(
                    AgentActivityItem(
                        step_index=2,
                        agent_name="gap_engine",
                        status="completed",
                        decision_summary=(
                            f"Baseline ATS={baseline_ats.total_score}; "
                            f"plausible gaps={len(gap_report.plausible_gaps())}."
                        ),
                    )
                )

                profile, next_q, should_stop, _ = run_interviewer_step(
                    session_id=session_id,
                    path=PathMode.PATH_B,
                    job_profile=job_profile,
                    candidate_profile=candidate_profile,
                    gap_report=gap_report,
                    interview_turns=0,
                    max_questions=self._settings.max_path_b_questions,
                    latest_answer=None,
                    latest_action=None,
                    last_question=None,
                    gateway=self._gateway,
                    settings=self._settings,
                )
                state.candidate_profile = profile
                state.pending_question = next_q
                if should_stop or next_q is None:
                    state.status = SessionStatus.PROFILE_REVIEW
                    state.activity_log.append(
                        AgentActivityItem(
                            step_index=3,
                            agent_name="interviewer",
                            status="skipped",
                            decision_summary=(
                                "No plausible must-have gaps; skipped directly to Profile Review."
                            ),
                        )
                    )
                else:
                    state.status = SessionStatus.INTERVIEWING
                    state.activity_log.append(
                        AgentActivityItem(
                            step_index=3,
                            agent_name="interviewer",
                            status="completed",
                            decision_summary=(
                                f"Prepared gap Q1/{self._settings.max_path_b_questions}."
                            ),
                        )
                    )

        self._store.create_session(state)
        return to_summary_response(state)

    def get_session(self, session_id: str, owner_token_hash: str) -> SessionSummaryResponse:
        """Fetch current session summary scoped to owner."""
        state = self._store.get_session(session_id, owner_token_hash)
        return to_summary_response(state)

    def submit_answer(
        self,
        *,
        session_id: str,
        owner_token_hash: str,
        submission: AnswerSubmission,
    ) -> SessionSummaryResponse:
        """Process one HITL interview turn with revision check, idempotency, and guardrails."""
        state = self._store.get_session(session_id, owner_token_hash)
        if state.status != SessionStatus.INTERVIEWING or state.pending_question is None:
            raise ConflictError(
                f"Cannot submit interview answer while session is in state '{state.status.value}'."
            )
        if submission.revision != state.revision:
            raise ConflictError(
                f"Stale revision {submission.revision}; expected {state.revision}."
            )
        if submission.turn_id != state.pending_question.turn_id:
            raise ConflictError(
                f"Turn ID mismatch: expected '{state.pending_question.turn_id}'."
            )

        op_key = f"answer:{submission.turn_id}"
        cached = self._store.get_idempotent_response(session_id, op_key)
        if cached is not None:
            return SessionSummaryResponse.model_validate_json(cached)
        if not self._store.reserve_operation(session_id, op_key):
            raise ConflictError("Duplicate answer submission already in progress.")

        # Validate chat answer if action is REPLY
        cleaned_answer = submission.answer
        if submission.action == AnswerAction.REPLY:
            cleaned_answer, is_off_topic = validate_chat_answer(submission.answer, self._settings)
            if is_off_topic:
                # Redirect politely without saving any facts or consuming interview progress
                state.pending_question.why_it_matters = (
                    "Please stay focused on your relevant experience for this CV question."
                )
                state.activity_log.append(
                    AgentActivityItem(
                        step_index=len(state.activity_log) + 1,
                        agent_name="guardrails",
                        status="rejected",
                        decision_summary="Redirected off-topic chat without saving facts.",
                    )
                )
                self._store.save_session(state, expected_revision=state.revision)
                return to_summary_response(state)

        assert state.job_profile is not None
        max_q = (
            self._settings.max_path_a_questions
            if state.path == PathMode.PATH_A
            else self._settings.max_path_b_questions
        )
        new_turns = state.interview_turns + 1

        with self._tracer.span(
            session_id=session_id,
            name="interview_turn",
            metadata={"turn": new_turns, "action": submission.action.value},
        ):
            updated_profile, next_q, should_stop, _ = run_interviewer_step(
                session_id=session_id,
                path=state.path,
                job_profile=state.job_profile,
                candidate_profile=state.candidate_profile,
                gap_report=state.gap_report,
                interview_turns=new_turns,
                max_questions=max_q,
                latest_answer=cleaned_answer if submission.action == AnswerAction.REPLY else "",
                latest_action=submission.action,
                last_question=state.pending_question,
                gateway=self._gateway,
                settings=self._settings,
            )

        prev_rev = state.revision
        state.candidate_profile = updated_profile
        state.interview_turns = new_turns
        state.revision += 1

        if should_stop or next_q is None:
            state.pending_question = None
            state.status = SessionStatus.PROFILE_REVIEW
            state.activity_log.append(
                AgentActivityItem(
                    step_index=len(state.activity_log) + 1,
                    agent_name="interviewer",
                    status="completed",
                    decision_summary=(
                        f"Interview finished after {new_turns} turn(s); ready for review."
                    ),
                )
            )
        else:
            state.pending_question = next_q
            state.activity_log.append(
                AgentActivityItem(
                    step_index=len(state.activity_log) + 1,
                    agent_name="interviewer",
                    status="completed",
                    decision_summary=(
                        f"Recorded turn {new_turns}; issued Q{next_q.question_number}/{max_q}."
                    ),
                )
            )

        self._store.save_session(state, expected_revision=prev_rev)
        resp = to_summary_response(state)
        self._store.save_idempotent_response(session_id, op_key, resp.model_dump_json())
        return resp

    def patch_profile(
        self,
        *,
        session_id: str,
        owner_token_hash: str,
        patch: ProfileEditPatch,
    ) -> SessionSummaryResponse:
        """Apply user profile edits, increment revision, and invalidate stale approvals/files."""
        state = self._store.get_session(session_id, owner_token_hash)
        if state.status not in (
            SessionStatus.PROFILE_REVIEW,
            SessionStatus.PROFILE_CONFIRMED,
            SessionStatus.READY,
            SessionStatus.FAILED,
        ):
            raise ConflictError(
                f"Profile cannot be edited while session is in state '{state.status.value}'."
            )
        if patch.expected_revision != state.revision:
            raise ConflictError(
                f"Stale revision {patch.expected_revision}; current is {state.revision}."
            )

        profile = state.candidate_profile.model_copy(deep=True)
        for edit in patch.edits:
            if edit.op == "set_header":
                if edit.full_name is not None:
                    profile.full_name = edit.full_name.strip()
                if edit.contact_line is not None:
                    profile.contact_line = edit.contact_line.strip()
            elif edit.op == "add":
                if not edit.value or not edit.value.strip() or not edit.category:
                    raise BadInputError("Adding a fact requires category and non-empty value.")
                next_num = len(profile.facts) + 1
                profile.facts.append(
                    FactItem(
                        fact_id=f"F-{next_num:03d}",
                        role_id=edit.role_id,
                        category=edit.category,
                        raw_value=edit.value.strip(),
                        normalized_value=edit.value.strip().lower(),
                        status=FactStatus.CONFIRMED,
                        source_type=SourceType.USER_EDIT,
                        source_locator=f"user_edit:rev_{state.revision + 1}",
                        verbatim_excerpt=edit.value.strip(),
                    )
                )
            elif edit.op == "update":
                target = next((f for f in profile.facts if f.fact_id == edit.fact_id), None)
                if target is None:
                    raise NotFoundError(f"Fact '{edit.fact_id}' not found.")
                if target.immutable and state.path == PathMode.PATH_B:
                    raise BadInputError(
                        f"Immutable Path B field '{target.category.value}' cannot be altered "
                        "without re-uploading CV."
                    )
                if not edit.value or not edit.value.strip():
                    raise BadInputError("Updated fact value cannot be empty.")
                target.raw_value = edit.value.strip()
                target.normalized_value = edit.value.strip().lower()
                target.verbatim_excerpt = edit.value.strip()
                target.source_type = SourceType.USER_EDIT
            elif edit.op == "remove":
                target = next((f for f in profile.facts if f.fact_id == edit.fact_id), None)
                if target is None:
                    raise NotFoundError(f"Fact '{edit.fact_id}' not found.")
                target.status = FactStatus.SUPERSEDED
            elif edit.op == "resolve_conflict":
                conf = next(
                    (c for c in profile.conflicts if c.conflict_id == edit.conflict_id), None
                )
                if conf is None:
                    raise NotFoundError(f"Conflict '{edit.conflict_id}' not found.")
                conf.resolved = True
                conf.resolution_note = edit.value or "Resolved by user."

        prev_rev = state.revision
        state.candidate_profile = profile
        state.revision += 1
        state.confirmed_revision = None
        state.approved_draft = None
        state.final_ats = None
        state.artifacts = []
        state.status = SessionStatus.PROFILE_REVIEW

        self._store.save_session(state, expected_revision=prev_rev)
        return to_summary_response(state)

    def confirm_profile(self, *, session_id: str, owner_token_hash: str) -> SessionSummaryResponse:
        """Explicit user approval locking the current revision before CV generation."""
        state = self._store.get_session(session_id, owner_token_hash)
        if state.status not in (SessionStatus.PROFILE_REVIEW, SessionStatus.PROFILE_CONFIRMED):
            raise ConflictError(
                f"Cannot confirm profile from state '{state.status.value}'."
            )
        if state.candidate_profile.unresolved_conflicts():
            raise ConflictError(
                "Resolve all date/employer conflicts before confirming your profile."
            )
        if not state.candidate_profile.full_name or not state.candidate_profile.contact_line:
            raise ConflictError(
                "Candidate full name and contact details must be set before confirming."
            )
        if not state.candidate_profile.confirmed_facts():
            raise ConflictError("At least one verified fact is required to build a CV.")

        prev_rev = state.revision
        state.confirmed_revision = state.revision
        state.status = SessionStatus.PROFILE_CONFIRMED
        self._store.save_session(state, expected_revision=prev_rev)
        return to_summary_response(state)

    def generate_cv(
        self,
        *,
        session_id: str,
        owner_token_hash: str,
        idempotency_key: str,
        skip_fact_checker: bool = False,
    ) -> tuple[SessionSummaryResponse, bool]:
        """Run bounded Writer <-> Fact-Checker + render DOCX/PDF + final ATS.

        Returns `(response, is_replay)`.
        """
        state = self._store.get_session(session_id, owner_token_hash)
        if state.status == SessionStatus.INTERVIEWING:
            raise ConflictError("Complete the interview before generating the CV.")
        if state.confirmed_revision is None or state.confirmed_revision != state.revision:
            raise ConflictError("Review and confirm your profile before generating.")

        op_key = f"generate:rev_{state.revision}:{idempotency_key}"
        cached = self._store.get_idempotent_response(session_id, op_key)
        if cached is not None:
            return SessionSummaryResponse.model_validate_json(cached), True
        if not self._store.reserve_operation(session_id, op_key):
            raise ConflictError("CV generation already in progress for this idempotency key.")

        assert state.job_profile is not None
        prev_rev = state.revision
        state.status = SessionStatus.GENERATING
        state.writer_attempts = 0
        state.checker_attempts = 0
        state.fact_check_history = []

        last_report: FactCheckReport | None = None
        last_draft = None
        verified_draft = None

        with self._tracer.span(
            session_id=session_id,
            name="generate_cv",
            metadata={"path": state.path.value, "revision": state.revision},
        ):
            while state.writer_attempts < self._settings.max_writer_attempts:
                state.writer_attempts += 1
                draft, _ = run_cv_writer(
                    session_id=session_id,
                    path=state.path,
                    job_profile=state.job_profile,
                    candidate_profile=state.candidate_profile,
                    profile_revision=state.revision,
                    previous_rejection=last_report,
                    gateway=self._gateway,
                    settings=self._settings,
                )
                last_draft = draft
                state.activity_log.append(
                    AgentActivityItem(
                        step_index=len(state.activity_log) + 1,
                        agent_name="cv_writer",
                        status="completed",
                        decision_summary=f"Generated CVDraft attempt {state.writer_attempts}.",
                        attempt=state.writer_attempts,
                    )
                )

                if skip_fact_checker:
                    verified_draft = draft
                    state.activity_log.append(
                        AgentActivityItem(
                            step_index=len(state.activity_log) + 1,
                            agent_name="fact_checker",
                            status="skipped",
                            decision_summary="Eval ablation mode: Fact-Checker disabled.",
                        )
                    )
                    break

                state.checker_attempts += 1
                report, _ = run_fact_checker(
                    session_id=session_id,
                    attempt=state.checker_attempts,
                    path=state.path,
                    draft=draft,
                    profile=state.candidate_profile,
                    gateway=self._gateway,
                    settings=self._settings,
                )
                last_report = report
                state.fact_check_history.append(report)
                state.activity_log.append(
                    AgentActivityItem(
                        step_index=len(state.activity_log) + 1,
                        agent_name="fact_checker",
                        status="completed" if report.passed else "rejected",
                        decision_summary=(
                            f"Check #{state.checker_attempts}: "
                            f"{'PASSED' if report.passed else f'REJECTED {report.rejected_count}'}"
                        ),
                        attempt=state.checker_attempts,
                    )
                )
                if report.passed:
                    verified_draft = draft
                    break

            # Retry limit reached -> deterministic prune of optional rejected claims + final recheck
            if verified_draft is None and last_report is not None:
                if last_report.blocked_reason:
                    state.status = SessionStatus.FAILED
                    state.last_error_code = "VERIFICATION_BLOCKED"
                    self._store.save_session(state, expected_revision=prev_rev)
                    raise ConflictError(
                        f"Verification blocked export: {last_report.blocked_reason}"
                    )

                assert last_draft is not None
                pruned_draft, pruned_items = prune_optional_rejected_claims(last_draft, last_report)
                state.checker_attempts += 1
                final_report, _ = run_fact_checker(
                    session_id=session_id,
                    attempt=state.checker_attempts,
                    path=state.path,
                    draft=pruned_draft,
                    profile=state.candidate_profile,
                    gateway=self._gateway,
                    settings=self._settings,
                )
                state.fact_check_history.append(final_report)
                if not final_report.passed:
                    state.status = SessionStatus.FAILED
                    state.last_error_code = "VERIFICATION_BLOCKED"
                    self._store.save_session(state, expected_revision=prev_rev)
                    raise ConflictError(
                        "Export blocked: unverified claims remained after deterministic pruning."
                    )
                verified_draft = pruned_draft
                state.activity_log.append(
                    AgentActivityItem(
                        step_index=len(state.activity_log) + 1,
                        agent_name="controller_prune",
                        status="pruned",
                        decision_summary=(
                            f"Pruned {len(pruned_items)} unverified optional claim(s); "
                            "final check passed."
                        ),
                    )
                )

            assert verified_draft is not None
            output_violations = validate_output_safety(verified_draft)
            if output_violations:
                state.status = SessionStatus.FAILED
                self._store.save_session(state, expected_revision=prev_rev)
                raise BadInputError(
                    "Output guardrail blocked export: " + "; ".join(output_violations)
                )

            session_dir = Path(self._settings.files_storage_dir) / session_id
            artifacts, audit, engine_used = export_verified_bundle(
                session_id=session_id,
                draft=verified_draft,
                session_dir=session_dir,
                settings=self._settings,
            )

            plain = draft_to_plain_text(verified_draft)
            final_ats = score_ats_document(
                job_profile=state.job_profile,
                text_body=plain,
                page_count=audit.pdf_page_count,
                has_contact_block=bool(verified_draft.contact_line),
                has_standard_headings=True,
                is_selectable_text=True,
                is_single_column=True,
                candidate_profile=state.candidate_profile,
            )

            state.approved_draft = verified_draft
            state.artifacts = artifacts
            state.final_ats = final_ats
            state.status = SessionStatus.READY
            state.activity_log.append(
                AgentActivityItem(
                    step_index=len(state.activity_log) + 1,
                    agent_name="exporter",
                    status="completed",
                    decision_summary=(
                        f"Exported PDF ({engine_used}, {audit.pdf_page_count}p) & DOCX; "
                        f"ATS={final_ats.total_score} ({final_ats.fit_tier.value})."
                    ),
                )
            )

        self._store.save_session(state, expected_revision=prev_rev)
        resp = to_summary_response(state)
        self._store.save_idempotent_response(session_id, op_key, resp.model_dump_json())
        return resp, False

    def get_ats_report(
        self, session_id: str, owner_token_hash: str
    ) -> dict[str, ATSReport | None]:
        """Return baseline (Path B) and final ATS reports."""
        state = self._store.get_session(session_id, owner_token_hash)
        if state.baseline_ats is None and state.final_ats is None:
            raise ConflictError("ATS report is not available yet.")
        return {"baseline_ats": state.baseline_ats, "final_ats": state.final_ats}

    def get_activity(
        self, session_id: str, owner_token_hash: str
    ) -> dict[str, list]:
        """Return sanitized ordered agent activity and Fact-Checker verdicts."""
        state = self._store.get_session(session_id, owner_token_hash)
        return {
            "activity_log": [a.model_dump() for a in state.activity_log],
            "fact_check_history": [r.model_dump() for r in state.fact_check_history],
        }

    def list_files(self, session_id: str, owner_token_hash: str) -> list[FileArtifactMeta]:
        """Expose artifact metadata only after READY verification succeeds."""
        state = self._store.get_session(session_id, owner_token_hash)
        if state.status != SessionStatus.READY or not state.artifacts:
            raise ConflictError("Downloadable files are not ready until CV generation succeeds.")
        return state.artifacts

    def get_file_path(
        self, session_id: str, owner_token_hash: str, fmt: str
    ) -> tuple[Path, str]:
        """Verify ownership, READY status, and return artifact disk path + media type."""
        if fmt not in ("pdf", "docx"):
            raise NotFoundError(f"Unsupported artifact format '{fmt}'.")
        artifacts = self.list_files(session_id, owner_token_hash)
        meta = next((a for a in artifacts if a.format == fmt), None)
        if meta is None:
            raise NotFoundError(f"Artifact '{fmt}' not found.")
        path = (Path(self._settings.files_storage_dir) / session_id / meta.filename).resolve()
        if not path.exists():
            raise NotFoundError(f"Artifact '{fmt}' is missing on disk.")
        media = (
            "application/pdf"
            if fmt == "pdf"
            else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        return path, media

    def delete_session(self, session_id: str, owner_token_hash: str) -> None:
        """Delete session DB records, idempotency keys, and output files."""
        self._store.delete_session(session_id, owner_token_hash)


def serialize_verdicts_json(reports: list[FactCheckReport]) -> str:
    """Helper for debugging/telemetry export."""
    return json.dumps([r.model_dump() for r in reports], default=str)
