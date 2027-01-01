"""Post-render audit verifying DOCX and PDF files open cleanly with identical verified content."""

from dataclasses import dataclass
from pathlib import Path

import pdfplumber
from docx import Document

from schemas import CVDraft


@dataclass(frozen=True)
class RenderAuditResult:
    """Inspection result from reopening rendered DOCX and PDF artifacts."""

    passed: bool
    pdf_page_count: int
    pdf_text: str
    docx_text: str
    errors: list[str]


def verify_rendered_artifacts(
    *,
    draft: CVDraft,
    docx_path: Path,
    pdf_path: Path,
) -> RenderAuditResult:
    """Reopen generated DOCX and PDF and confirm selectable text, sections, and header match."""
    errors: list[str] = []

    if not docx_path.exists() or docx_path.stat().st_size == 0:
        errors.append("Generated DOCX file is missing or empty.")
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        errors.append("Generated PDF file is missing or empty.")
    if errors:
        return RenderAuditResult(False, 0, "", "", errors)

    # 1. Inspect DOCX
    doc = Document(str(docx_path))
    if len(doc.tables) > 0:
        errors.append("ATS violation: DOCX must not use layout tables.")
    docx_text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())

    # 2. Inspect PDF
    pdf_pages: list[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        pdf_page_count = len(pdf.pages)
        for page in pdf.pages:
            pdf_pages.append((page.extract_text() or "").strip())
    pdf_text = "\n".join(pdf_pages).strip()

    if len("".join(pdf_text.split())) < 30:
        errors.append("Generated PDF has insufficient selectable text.")

    # 3. Verify key headings & locked candidate/employer strings appear in both outputs
    required_snippets = [draft.header_name.strip()]
    if draft.summary.strip():
        required_snippets.append("SUMMARY")
    if draft.experiences:
        required_snippets.append("EXPERIENCE")
        required_snippets.append(draft.experiences[0].employer.strip())
    if draft.skill_groups:
        required_snippets.append("SKILLS")
    if draft.education:
        required_snippets.append("EDUCATION")

    docx_lower = docx_text.lower()
    pdf_lower = pdf_text.lower()
    for snippet in required_snippets:
        low = snippet.lower()
        if low not in docx_lower:
            errors.append(f"DOCX missing expected verified snippet: '{snippet}'.")
        if low not in pdf_lower:
            errors.append(f"PDF missing expected verified snippet: '{snippet}'.")

    return RenderAuditResult(
        passed=len(errors) == 0,
        pdf_page_count=pdf_page_count,
        pdf_text=pdf_text,
        docx_text=docx_text,
        errors=errors,
    )
