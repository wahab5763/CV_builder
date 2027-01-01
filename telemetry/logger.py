"""Structured JSON logger with automatic PII and secret redaction.

Never logs API keys, session owner tokens, raw CV text, or candidate contact info.
"""

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
    re.compile(r"\b(?:pk|sk)-lf-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b", re.IGNORECASE),
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-().]{7,}\d)(?!\d)")

_BLOCKED_KEYS: frozenset[str] = frozenset(
    {
        "raw_cv_text",
        "cv_text",
        "raw_jd_text",
        "answer",
        "verbatim_excerpt",
        "contact_line",
        "full_name",
        "owner_token",
        "owner_token_hash",
        "api_key",
        "password",
        "secret",
    }
)


def redact_text(value: str) -> str:
    """Scrub secret tokens, emails, and phone numbers from any log string."""
    cleaned = value
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


def sanitize_log_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Recursively mask sensitive keys and PII strings in structured log records."""
    sanitized: dict[str, Any] = {}
    for key, val in payload.items():
        if key.lower() in _BLOCKED_KEYS:
            sanitized[key] = "[MASKED]"
        elif isinstance(val, dict):
            sanitized[key] = sanitize_log_payload(val)
        elif isinstance(val, list):
            sanitized[key] = [
                sanitize_log_payload(item)
                if isinstance(item, dict)
                else (redact_text(item) if isinstance(item, str) else item)
                for item in val
            ]
        elif isinstance(val, str):
            sanitized[key] = redact_text(val)
        else:
            sanitized[key] = val
    return sanitized


class JsonFormatter(logging.Formatter):
    """Emit single-line JSON logs with strict PII/secret sanitization."""

    def format(self, record: logging.LogRecord) -> str:
        base: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            base.update(sanitize_log_payload(extra))
        if record.exc_info:
            base["exception"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(base, default=str)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a configured JSON logger instance."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    return logger
