"""Pydantic v2 domain contracts, structured agent I/O schemas, and API DTOs.

Design principles:
- Strict validation (`extra="forbid"`) prevents silent hallucinated fields from LLMs
  or malformed API payloads.
- Every factual claim in `CandidateProfile` carries an explicit provenance `source_locator`
  and `verbatim_excerpt` verified programmatically against source text.
- Revision locking (`revision` / `confirmed_revision`) ensures stale approvals or drafts
  cannot be exported after profile edits.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    """Base schema rejecting unknown fields at every system boundary."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ---------------------------------------------------------------------------
# Enums & Lifecycle State
# ---------------------------------------------------------------------------


class PathMode(StrEnum):
    """Entry workflow selected by user/router."""

    PATH_A = "A"  # Build from scratch (JD only)
    PATH_B = "B"  # Optimize existing CV (CV + JD)


class SessionStatus(StrEnum):
    """Formal state machine governing valid API transitions."""

    CREATED = "CREATED"
    ANALYZING = "ANALYZING"
    INTERVIEWING = "INTERVIEWING"
    PROFILE_REVIEW = "PROFILE_REVIEW"
    PROFILE_CONFIRMED = "PROFILE_CONFIRMED"
    GENERATING = "GENERATING"
    VERIFYING = "VERIFYING"
    RENDERING = "RENDERING"
    READY = "READY"
    EXPIRED = "EXPIRED"
    DELETED = "DELETED"
    FAILED = "FAILED"


class FactCategory(StrEnum):
    """Granular classification for provenance and immutability rules."""

    EMPLOYER = "employer"
    ROLE = "role"
    DATE = "date"
    DEGREE = "degree"
    CERTIFICATION = "certification"
    SKILL = "skill"
    TOOL = "tool"
    METRIC = "metric"
    ACHIEVEMENT = "achievement"
    PROJECT = "project"
    CONTACT = "contact"


IMMUTABLE_CATEGORIES: frozenset[FactCategory] = frozenset(
    {
        FactCategory.EMPLOYER,
        FactCategory.ROLE,
        FactCategory.DATE,
        FactCategory.DEGREE,
        FactCategory.CERTIFICATION,
    }
)


class FactStatus(StrEnum):
    """Evidence status preventing denied/disputed items from leaking into CVs."""

    CONFIRMED = "confirmed"
    PENDING = "pending"
    DISPUTED = "disputed"
    DENIED = "denied"
    SUPERSEDED = "superseded"


class SourceType(StrEnum):
    """Origin channel of a candidate fact."""

    CV_BLOCK = "cv_block"
    INTERVIEW_ANSWER = "interview_answer"
    USER_EDIT = "user_edit"


class ClaimVerdictStatus(StrEnum):
    """Independent Fact-Checker decision per atomic claim."""

    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    EXAGGERATED = "EXAGGERATED"
    IMMUTABLE_MISMATCH = "IMMUTABLE_MISMATCH"
    MISATTRIBUTED = "MISATTRIBUTED"
    UNCLEAR = "UNCLEAR"


class FitTier(StrEnum):
    """Honest candidate-to-JD alignment classification."""

    STRONG = "STRONG"
    MODERATE = "MODERATE"
    WEAK = "WEAK"
    UNAVAILABLE = "UNAVAILABLE"


# ---------------------------------------------------------------------------
# Job Analysis & Gap Analysis Models
# ---------------------------------------------------------------------------


class JobRequirement(StrictModel):
    """Single parsed requirement traced directly to a span in the job description."""

    req_id: str = Field(..., pattern=r"^R-\d{2,4}$")
    text: str = Field(..., min_length=1, max_length=400)
    normalized_term: str = Field(..., min_length=1, max_length=120)
    aliases: list[str] = Field(default_factory=list)
    priority: Literal["must_have", "nice_to_have"]
    jd_span: str = Field(..., min_length=1, max_length=500)
    status: Literal["explicit", "uncertain"] = "explicit"


class JobProfile(StrictModel):
    """Structured output of the Job Analyst agent."""

    is_valid_jd: bool = True
    rejection_reason: str | None = None
    target_role: str = Field(default="", max_length=150)
    seniority: str = Field(default="", max_length=80)
    domain: str = Field(default="", max_length=100)
    requirements: list[JobRequirement] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    ats_keywords: list[str] = Field(default_factory=list)

    def must_have_terms(self) -> list[JobRequirement]:
        """Return deduplicated must-have requirements."""
        return [r for r in self.requirements if r.priority == "must_have"]


class GapClassification(StrEnum):
    """Deterministic/analyst gap bucket driving Path B questioning."""

    DIRECT_MATCH = "direct_match"
    TRANSFERABLE_ONLY = "transferable_only"
    MISSING_PLAUSIBLE = "missing_plausible"
    MISSING_NO_SIGNAL = "missing_no_signal"


class GapEntry(StrictModel):
    """Mapping between a job requirement and candidate evidence."""

    req_id: str
    requirement_text: str
    priority: Literal["must_have", "nice_to_have"]
    classification: GapClassification
    supporting_fact_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(..., max_length=400)


class GapReport(StrictModel):
    """Full Path B gap comparison shown before gap interviewing."""

    entries: list[GapEntry] = Field(default_factory=list)
    reading_order_warnings: list[str] = Field(default_factory=list)

    def plausible_gaps(self) -> list[GapEntry]:
        """Return only essential gaps worth asking the candidate about."""
        return [
            e
            for e in self.entries
            if e.priority == "must_have" and e.classification == GapClassification.MISSING_PLAUSIBLE
        ]


# ---------------------------------------------------------------------------
# Candidate Evidence & Provenance Models
# ---------------------------------------------------------------------------


class FactItem(StrictModel):
    """Atomic, provenance-locked candidate fact."""

    fact_id: str = Field(..., pattern=r"^F-\d{3,5}$")
    role_id: str | None = Field(
        default=None,
        description="Binds tools, metrics, and bullets strictly to one employer/project.",
    )
    category: FactCategory
    raw_value: str = Field(..., min_length=1, max_length=1000)
    normalized_value: str = Field(..., min_length=1, max_length=1000)
    status: FactStatus = FactStatus.CONFIRMED
    source_type: SourceType
    source_locator: str = Field(..., min_length=1, max_length=120)
    verbatim_excerpt: str = Field(..., min_length=1, max_length=1000)
    immutable: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _enforce_immutability_flag(self) -> "FactItem":
        if self.category in IMMUTABLE_CATEGORIES:
            self.immutable = True
        return self


class ConflictRecord(StrictModel):
    """Explicit contradiction surfaced for user resolution (never auto-merged)."""

    conflict_id: str
    field_name: str
    existing_fact_id: str
    existing_value: str
    incoming_value: str
    incoming_source: str
    resolved: bool = False
    resolution_note: str | None = None


class CandidateProfile(StrictModel):
    """Ground-truth repository of all candidate facts, denials, and conflicts."""

    full_name: str | None = Field(default=None, max_length=120)
    contact_line: str | None = Field(default=None, max_length=300)
    facts: list[FactItem] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)

    def confirmed_facts(self) -> list[FactItem]:
        """Return only approved/confirmed facts eligible for CV synthesis."""
        return [f for f in self.facts if f.status == FactStatus.CONFIRMED]

    def denied_terms(self) -> list[str]:
        """Return normalized values explicitly denied by the candidate."""
        return [f.normalized_value for f in self.facts if f.status == FactStatus.DENIED]

    def unresolved_conflicts(self) -> list[ConflictRecord]:
        """Return open contradictions blocking CV generation."""
        return [c for c in self.conflicts if not c.resolved]


# ---------------------------------------------------------------------------
# Interview & Profile Mutation Models
# ---------------------------------------------------------------------------


class InterviewQuestion(StrictModel):
    """Single focused prompt presented to the user."""

    turn_id: str
    question_number: int = Field(..., ge=1)
    max_questions: int = Field(..., ge=1)
    target_req_id: str | None = None
    target_role_id: str | None = None
    question_text: str = Field(..., min_length=5, max_length=600)
    why_it_matters: str = Field(..., min_length=3, max_length=300)
    is_follow_up: bool = False


class AnswerAction(StrEnum):
    """User action during an interview turn."""

    REPLY = "reply"
    SKIP = "skip"
    DENY = "deny"  # "I don't have this"
    FINISH = "finish"


class AnswerSubmission(StrictModel):
    """API payload for submitting a candidate's interview response."""

    turn_id: str = Field(..., min_length=1, max_length=64)
    revision: int = Field(..., ge=1)
    action: AnswerAction = AnswerAction.REPLY
    answer: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def _validate_reply_text(self) -> "AnswerSubmission":
        if self.action == AnswerAction.REPLY and not self.answer.strip():
            raise ValueError("Non-empty answer is required when action is 'reply'.")
        return self


class ProfilePatchItem(StrictModel):
    """Field-level edit operation submitted from the Profile Review UI."""

    op: Literal["add", "update", "remove", "resolve_conflict", "set_header"]
    fact_id: str | None = None
    conflict_id: str | None = None
    category: FactCategory | None = None
    role_id: str | None = None
    value: str | None = Field(default=None, max_length=1000)
    full_name: str | None = Field(default=None, max_length=120)
    contact_line: str | None = Field(default=None, max_length=300)


class ProfileEditPatch(StrictModel):
    """Revision-checked batch update for Profile Review."""

    expected_revision: int = Field(..., ge=1)
    edits: list[ProfilePatchItem] = Field(..., min_length=1, max_length=50)


# ---------------------------------------------------------------------------
# CV Draft, Verification, Change Log & ATS Scoring Models
# ---------------------------------------------------------------------------


class CVBullet(StrictModel):
    """Single CV bullet strictly linked to one or more verified FactItems."""

    claim_id: str = Field(..., pattern=r"^C-\d{3,5}$")
    text: str = Field(..., min_length=3, max_length=500)
    supporting_fact_ids: list[str] = Field(..., min_length=1)
    relevance_req_ids: list[str] = Field(default_factory=list)


class ExperienceBlock(StrictModel):
    """Work or project block with locked immutable metadata."""

    role_id: str
    employer: str = Field(..., min_length=1, max_length=150)
    title: str = Field(..., min_length=1, max_length=150)
    date_range: str = Field(..., min_length=1, max_length=80)
    location: str | None = Field(default=None, max_length=100)
    bullets: list[CVBullet] = Field(default_factory=list)


class EducationBlock(StrictModel):
    """Education/certification entry locked to verified source facts."""

    institution: str = Field(..., min_length=1, max_length=180)
    degree_or_cert: str = Field(..., min_length=1, max_length=180)
    date_range: str = Field(default="", max_length=80)
    supporting_fact_ids: list[str] = Field(..., min_length=1)


class SkillEntry(StrictModel):
    """Skill entry backed by an explicit FactItem."""

    name: str = Field(..., min_length=1, max_length=100)
    supporting_fact_ids: list[str] = Field(..., min_length=1)


class SkillGroup(StrictModel):
    """Named group of verified skills (strict JSON-schema compatible)."""

    category: str = Field(..., min_length=1, max_length=80)
    skills: list[SkillEntry] = Field(default_factory=list)


class ChangeLogEntry(StrictModel):
    """Explainable Path B diff entry documenting each material alteration."""

    section: str
    before: str
    after: str
    reason: str
    fact_ids: list[str] = Field(default_factory=list)


class CVDraft(StrictModel):
    """Complete structured CV output bound to an approved profile revision."""

    profile_revision: int = Field(..., ge=1)
    header_name: str = Field(..., min_length=1, max_length=120)
    contact_line: str = Field(..., min_length=1, max_length=300)
    summary: str = Field(..., min_length=10, max_length=1200)
    summary_fact_ids: list[str] = Field(..., min_length=1)
    section_order: list[str] = Field(
        default_factory=lambda: ["Summary", "Experience", "Skills", "Education"]
    )
    experiences: list[ExperienceBlock] = Field(default_factory=list)
    skill_groups: list[SkillGroup] = Field(default_factory=list)
    education: list[EducationBlock] = Field(default_factory=list)
    change_log: list[ChangeLogEntry] = Field(default_factory=list)


class ClaimVerdict(StrictModel):
    """Per-claim Fact-Checker evaluation stored in execution order."""

    claim_id: str
    claim_text: str
    cited_fact_ids: list[str]
    verdict: ClaimVerdictStatus
    reason: str
    is_optional: bool = True


class FactCheckReport(StrictModel):
    """Aggregated Fact-Checker result for one draft attempt."""

    attempt: int = Field(..., ge=1)
    passed: bool
    verdicts: list[ClaimVerdict] = Field(default_factory=list)
    rejected_count: int = Field(default=0, ge=0)
    blocked_reason: str | None = None


class ATSBreakdown(StrictModel):
    """Deterministic 70/10/10/10 component score breakdown."""

    keyword_coverage_70: float | None = Field(default=None, ge=0, le=70)
    structure_10: float = Field(..., ge=0, le=10)
    length_10: float = Field(..., ge=0, le=10)
    formatting_10: float = Field(..., ge=0, le=10)


class ATSReport(StrictModel):
    """Explainable ATS report for baseline and/or final verified outputs."""

    score_available: bool = True
    total_score: int | None = Field(default=None, ge=0, le=100)
    breakdown: ATSBreakdown
    fit_tier: FitTier
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    page_count: int = Field(default=1, ge=1)


# ---------------------------------------------------------------------------
# Session, Activity, Error & API Response Contracts
# ---------------------------------------------------------------------------


class AgentActivityItem(StrictModel):
    """Sanitized activity timeline entry displayed in the UI Agent Activity panel."""

    step_index: int
    agent_name: str
    status: Literal["completed", "rejected", "pruned", "blocked", "skipped"]
    decision_summary: str
    latency_ms: int = 0
    attempt: int = 1
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class FileArtifactMeta(StrictModel):
    """Metadata for a published downloadable CV artifact."""

    format: Literal["pdf", "docx"]
    filename: str
    size_bytes: int = Field(..., ge=1)
    sha256: str
    download_url: str


class SessionState(StrictModel):
    """Authoritative server-side session record persisted across turns & restarts."""

    session_id: str
    owner_token_hash: str
    path: PathMode
    status: SessionStatus = SessionStatus.CREATED
    revision: int = Field(default=1, ge=1)
    confirmed_revision: int | None = None
    interview_turns: int = Field(default=0, ge=0)
    writer_attempts: int = Field(default=0, ge=0)
    checker_attempts: int = Field(default=0, ge=0)
    raw_jd_text: str = ""
    raw_cv_text: str | None = None
    job_profile: JobProfile | None = None
    candidate_profile: CandidateProfile = Field(default_factory=CandidateProfile)
    gap_report: GapReport | None = None
    pending_question: InterviewQuestion | None = None
    baseline_ats: ATSReport | None = None
    final_ats: ATSReport | None = None
    approved_draft: CVDraft | None = None
    fact_check_history: list[FactCheckReport] = Field(default_factory=list)
    activity_log: list[AgentActivityItem] = Field(default_factory=list)
    artifacts: list[FileArtifactMeta] = Field(default_factory=list)
    last_error_code: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime | None = None

    @field_validator("raw_jd_text")
    @classmethod
    def _strip_jd(cls, value: str) -> str:
        return value.strip()


class ErrorEnvelope(StrictModel):
    """Consistent JSON error contract across all 4xx/5xx API responses."""

    code: str
    message: str
    field: str | None = None
    request_id: str
    retryable: bool = False


class HealthResponse(StrictModel):
    """Liveness and readiness probe payload."""

    status: Literal["ok", "degraded"]
    environment: str
    storage_backend: str
    pdf_engine: str
    llm_configured: bool
    version: str


class SessionSummaryResponse(StrictModel):
    """Safe API projection returned by GET/POST session routes (never leaks internal hashes)."""

    session_id: str
    path: PathMode
    status: SessionStatus
    revision: int
    confirmed_revision: int | None = None
    interview_turns: int
    job_profile: JobProfile | None = None
    gap_report: GapReport | None = None
    pending_question: InterviewQuestion | None = None
    candidate_profile: CandidateProfile
    baseline_ats: ATSReport | None = None
    final_ats: ATSReport | None = None
    change_log: list[ChangeLogEntry] = Field(default_factory=list)
    activity_log: list[AgentActivityItem] = Field(default_factory=list)
    artifacts: list[FileArtifactMeta] = Field(default_factory=list)
    next_action: str
