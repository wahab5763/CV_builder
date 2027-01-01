"""Single-source bundle exporter generating verified DOCX + PDF + SHA-256 artifact metadata."""

import hashlib
from pathlib import Path

from config import Settings
from rendering.docx_renderer import render_docx
from rendering.pdf_renderer import render_pdf
from rendering.verifier import RenderAuditResult, verify_rendered_artifacts
from schemas import CVDraft, FileArtifactMeta


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_verified_bundle(
    *,
    session_id: str,
    draft: CVDraft,
    session_dir: Path,
    settings: Settings,
) -> tuple[list[FileArtifactMeta], RenderAuditResult, str]:
    """Render DOCX and PDF from identical `draft`, audit both files, and return metadata."""
    session_dir.mkdir(parents=True, exist_ok=True)
    docx_path = session_dir / "tailored_cv.docx"
    pdf_path = session_dir / "tailored_cv.pdf"

    render_docx(draft, docx_path)
    _, engine_used = render_pdf(
        draft=draft,
        docx_path=docx_path,
        pdf_path=pdf_path,
        settings=settings,
    )
    audit = verify_rendered_artifacts(
        draft=draft,
        docx_path=docx_path,
        pdf_path=pdf_path,
    )
    if not audit.passed:
        raise RuntimeError(f"Post-render audit failed: {'; '.join(audit.errors)}")

    artifacts = [
        FileArtifactMeta(
            format="pdf",
            filename="tailored_cv.pdf",
            size_bytes=pdf_path.stat().st_size,
            sha256=_sha256_file(pdf_path),
            download_url=f"/api/v1/sessions/{session_id}/files/pdf",
        ),
        FileArtifactMeta(
            format="docx",
            filename="tailored_cv.docx",
            size_bytes=docx_path.stat().st_size,
            sha256=_sha256_file(docx_path),
            download_url=f"/api/v1/sessions/{session_id}/files/docx",
        ),
    ]
    return artifacts, audit, engine_used
