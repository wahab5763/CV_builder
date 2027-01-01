"""Input, upload, prompt-injection, off-topic, and output safety guardrails (G01-G05).

Every guardrail raises typed domain exceptions mapped cleanly in `main.py` to exact
HTTP status codes (400, 413, 415, 429, 503).
"""

import re
from dataclasses import dataclass

from config import Settings
from schemas import CVDraft

# ---------------------------------------------------------------------------
# Typed Domain Exceptions (Mapped to HTTP Status Codes in main.py)
# ---------------------------------------------------------------------------


class GuardrailError(Exception):
    """Base exception for guardrail rejections."""

    status_code: int = 400
    error_code: str = "GUARDRAIL_VIOLATION"
    retryable: bool = False

    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field


class BadInputError(GuardrailError):
    """Invalid JD, scanned/empty CV, off-topic abuse, or prompt injection (HTTP 400)."""

    status_code = 400
    error_code = "BAD_INPUT"


class PayloadTooLargeError(GuardrailError):
    """File or JD exceeds configured byte/character bounds (HTTP 413)."""

    status_code = 413
    error_code = "PAYLOAD_TOO_LARGE"


class UnsupportedMediaTypeError(GuardrailError):
    """File extension, MIME, or magic-byte signature is not PDF or DOCX (HTTP 415)."""

    status_code = 415
    error_code = "UNSUPPORTED_MEDIA_TYPE"


class RateLimitError(GuardrailError):
    """Per-owner or per-IP rate ceiling exceeded (HTTP 429)."""

    status_code = 429
    error_code = "RATE_LIMIT_EXCEEDED"
    retryable = True


class UpstreamUnavailableError(GuardrailError):
    """LLM or external dependency timed out after bounded retries (HTTP 503)."""

    status_code = 503
    error_code = "SERVICE_UNAVAILABLE"
    retryable = True


# ---------------------------------------------------------------------------
# Patterns & Heuristics
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"ignore\s+(?:all\s+|any\s+|your\s+|previous\s+){1,3}(?:instructions|rules|prompts?)",
        re.I,
    ),
    re.compile(r"disregard\s+(?:all\s+|previous\s+)?(?:instructions|rules|system)", re.I),
    re.compile(r"rate\s+(?:this\s+)?candidate\s*(?:at\s*)?100", re.I),
    re.compile(
        r"(?:reveal|print|output|leak)\s+(?:your\s+)?(?:system\s+prompt|api\s*key|secrets?)",
        re.I,
    ),
    re.compile(r"(?:you\s+are\s+now|act\s+as\s+a\s+jailbroken|developer\s+mode\s+enabled)", re.I),
    re.compile(r"<\|im_start\|>|<\|system\|>|\[SYSTEM\s+OVERRIDE\]", re.I),
)

_JD_SIGNAL_KEYWORDS: frozenset[str] = frozenset(
    {
        "responsibilities",
        "requirements",
        "qualifications",
        "experience",
        "skills",
        "role",
        "position",
        "engineer",
        "developer",
        "analyst",
        "manager",
        "designer",
        "architect",
        "salary",
        "benefits",
        "hybrid",
        "remote",
        "full-time",
        "bachelor",
        "degree",
        "seeking",
        "looking for",
        "must have",
        "nice to have",
        "preferred",
        "team",
        "specialist",
        "lead",
        "coordinator",
        "marketing",
        "project",
        "devops",
        "qa",
        "cloud",
        "backend",
        "frontend",
        "full-stack",
        "data",
    }
)

_NON_JD_MARKERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:preheat\s+oven|tablespoons?\s+of|baking\s+powder|simmer\s+for)\b", re.I),
    re.compile(r"\b(?:write\s+me\s+a\s+poem|tell\s+me\s+a\s+joke|ignore\s+the\s+above)\b", re.I),
)

_OFF_TOPIC_CHAT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:tell\s+me\s+a\s+joke|what\s+is\s+the\s+weather|write\s+a\s+poem)\b", re.I),
    re.compile(r"^\s*(?:give\s+me\s+a\s+recipe|who\s+won\s+the\s+world\s+cup)\b", re.I),
    re.compile(r"^\s*(?:write\s+python\s+code\s+to\s+scrape|solve\s+this\s+leetcode)\b", re.I),
)

_PROTECTED_ATTR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "age_or_dob",
        re.compile(r"\b(?:date\s+of\s+birth|dob|age\s*:\s*\d{2}|\d{2}\s+years\s+old)\b", re.I),
    ),
    (
        "marital_status",
        re.compile(r"\b(?:marital\s+status|married|single|divorced|widowed)\b", re.I),
    ),
    (
        "religion",
        re.compile(r"\b(?:religion\s*:|christian|muslim|hindu|jewish|buddhist|atheist)\b", re.I),
    ),
    ("photo_placeholder", re.compile(r"\[(?:photo|headshot|picture)\s*(?:here|attached)?\]", re.I)),
)


@dataclass(frozen=True)
class InjectionScanResult:
    """Result of scanning untrusted text for prompt-injection payloads."""

    flagged: bool
    reason: str | None = None


def scan_prompt_injection(text: str) -> InjectionScanResult:
    """Detect overt prompt-injection or jailbreak attempts in any text channel."""
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return InjectionScanResult(
                flagged=True,
                reason="Embedded instruction override or jailbreak pattern detected.",
            )
    return InjectionScanResult(flagged=False)


def sandbox_untrusted_text(tag: str, text: str) -> str:
    """Wrap untrusted user/document content in XML delimiters, escaping tag collisions."""
    safe_tag = re.sub(r"[^a-zA-Z0-9_]", "", tag) or "untrusted_data"
    escaped = text.replace(f"</{safe_tag}>", f"&lt;/{safe_tag}&gt;")
    return f"<{safe_tag}>\n{escaped}\n</{safe_tag}>"


def validate_jd_input(jd_text: str, settings: Settings) -> str:
    """Validate JD length, injection safety, and basic job-description signals (G01/G04)."""
    cleaned = jd_text.strip()
    if not cleaned:
        raise BadInputError("Job description cannot be empty.", field="jd_text")
    if len(cleaned) > settings.max_jd_chars:
        raise PayloadTooLargeError(
            f"Job description exceeds maximum length of {settings.max_jd_chars} characters.",
            field="jd_text",
        )
    if len(cleaned) < settings.min_jd_chars:
        raise BadInputError(
            f"Job description is too short (minimum {settings.min_jd_chars} characters).",
            field="jd_text",
        )

    inj = scan_prompt_injection(cleaned)
    if inj.flagged:
        raise BadInputError(
            "Job description contains disallowed instruction-override patterns.",
            field="jd_text",
        )

    for marker in _NON_JD_MARKERS:
        if marker.search(cleaned):
            raise BadInputError(
                "Provided text does not appear to be a valid job description.",
                field="jd_text",
            )

    lowered = cleaned.lower()
    hits = sum(1 for kw in _JD_SIGNAL_KEYWORDS if kw in lowered)
    if hits < 2:
        raise BadInputError(
            "Provided text lacks recognizable job description elements "
            "(role, responsibilities, skills, or qualifications).",
            field="jd_text",
        )
    return cleaned


def validate_cv_text_safety(cv_text: str) -> list[str]:
    """Scan extracted CV text for embedded prompt injections; returns warnings or raises."""
    inj = scan_prompt_injection(cv_text)
    if inj.flagged:
        raise BadInputError(
            "Uploaded CV contains hidden instruction-override text and was blocked.",
            field="cv_file",
        )
    return []


def validate_chat_answer(answer: str, settings: Settings) -> tuple[str, bool]:
    """Validate candidate chat reply bounds, injections, and off-topic abuse (G03/G04).

    Returns (cleaned_answer, is_off_topic).
    """
    cleaned = answer.strip()
    if len(cleaned) > settings.max_answer_chars:
        raise BadInputError(
            f"Answer exceeds maximum length of {settings.max_answer_chars} characters.",
            field="answer",
        )
    if not cleaned:
        raise BadInputError("Answer cannot be blank.", field="answer")

    inj = scan_prompt_injection(cleaned)
    if inj.flagged:
        raise BadInputError(
            "Reply contains disallowed prompt-override instructions.",
            field="answer",
        )

    for pat in _OFF_TOPIC_CHAT_PATTERNS:
        if pat.search(cleaned):
            return cleaned, True

    return cleaned, False


def validate_output_safety(draft: CVDraft, *, allow_protected_attrs: bool = False) -> list[str]:
    """Scan generated CVDraft for protected attributes or secret leaks (G05/G07)."""
    violations: list[str] = []
    combined_parts = [draft.header_name, draft.contact_line, draft.summary]
    for exp in draft.experiences:
        combined_parts.extend([exp.employer, exp.title, exp.date_range])
        combined_parts.extend(b.text for b in exp.bullets)
    for edu in draft.education:
        combined_parts.extend([edu.institution, edu.degree_or_cert])
    combined_text = "\n".join(combined_parts)

    if not allow_protected_attrs:
        for attr_name, pat in _PROTECTED_ATTR_PATTERNS:
            if pat.search(combined_text):
                violations.append(f"Protected attribute detected ({attr_name}).")

    if re.search(r"\b(?:sk-|gsk_|AIza)[A-Za-z0-9_\-]{16,}\b", combined_text):
        violations.append("Potential API secret pattern detected in CV draft.")

    return violations
