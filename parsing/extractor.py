"""Unified CV file validation and layout-aware extraction entrypoint."""

from config import Settings
from guardrails import validate_cv_text_safety
from parsing.docx_parser import extract_docx
from parsing.models import ParsedDocument
from parsing.pdf_parser import extract_pdf
from parsing.validators import validate_upload_bytes


def parse_uploaded_cv(
    *,
    filename: str,
    content_type: str | None,
    raw_bytes: bytes,
    settings: Settings,
) -> ParsedDocument:
    """Validate upload bytes, extract located blocks, and run CV prompt-injection check."""
    fmt = validate_upload_bytes(
        filename=filename,
        content_type=content_type,
        raw_bytes=raw_bytes,
        settings=settings,
    )
    doc = extract_pdf(raw_bytes, settings) if fmt == "pdf" else extract_docx(raw_bytes)
    validate_cv_text_safety(doc.plain_text)
    return doc
