"""File upload validation: size cap, extension, MIME, magic bytes, and zip-bomb checks (G02)."""

import io
import zipfile
from pathlib import Path

from config import Settings
from guardrails import BadInputError, PayloadTooLargeError, UnsupportedMediaTypeError

_ALLOWED_EXTENSIONS = {".pdf", ".docx"}
_ALLOWED_MIMES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/octet-stream",  # Some browsers/Swagger clients send generic octet-stream
    "",
}


def validate_upload_bytes(
    *,
    filename: str,
    content_type: str | None,
    raw_bytes: bytes,
    settings: Settings,
) -> str:
    """Validate uploaded CV bytes and return canonical format ('pdf' or 'docx')."""
    if len(raw_bytes) == 0:
        raise BadInputError("Uploaded CV file is empty.", field="cv_file")

    if len(raw_bytes) > settings.max_cv_bytes:
        raise PayloadTooLargeError(
            f"Uploaded file exceeds maximum size of {settings.max_cv_bytes // (1024 * 1024)} MiB.",
            field="cv_file",
        )

    ext = Path(filename or "").suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise UnsupportedMediaTypeError(
            "Unsupported file type. Only PDF (.pdf) and DOCX (.docx) files are accepted.",
            field="cv_file",
        )

    declared_mime = (content_type or "").split(";")[0].strip().lower()
    if declared_mime not in _ALLOWED_MIMES:
        raise UnsupportedMediaTypeError(
            f"Unsupported Content-Type '{declared_mime}'. Expected PDF or DOCX.",
            field="cv_file",
        )

    if ext == ".pdf":
        # Magic bytes check (%PDF-)
        if not raw_bytes.lstrip().startswith(b"%PDF-"):
            raise UnsupportedMediaTypeError(
                "File content does not match PDF signature.",
                field="cv_file",
            )
        return "pdf"

    # DOCX magic bytes (PK zip header) + internal word/document.xml + zip-bomb check
    if not raw_bytes.startswith(b"PK\x03\x04"):
        raise UnsupportedMediaTypeError(
            "File content does not match DOCX archive signature.",
            field="cv_file",
        )

    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            names = set(zf.namelist())
            if "word/document.xml" not in names:
                raise UnsupportedMediaTypeError(
                    "Archive is not a valid DOCX document (missing word/document.xml).",
                    field="cv_file",
                )
            total_uncompressed = sum(info.file_size for info in zf.infolist())
            if total_uncompressed > settings.max_docx_expanded_bytes:
                raise PayloadTooLargeError(
                    "Expanded DOCX content exceeds maximum allowed safety limit.",
                    field="cv_file",
                )
    except zipfile.BadZipFile as exc:
        raise BadInputError(
            "Uploaded DOCX file is corrupted or unreadable.", field="cv_file"
        ) from exc

    return "docx"
