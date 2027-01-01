"""Single-source ATS-friendly PDF exporter (LibreOffice DOCX->PDF or ReportLab fallback)."""

import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from config import Settings
from schemas import CVDraft


def convert_docx_via_libreoffice(docx_path: Path, pdf_path: Path) -> bool:
    """Convert generated DOCX directly to PDF via headless LibreOffice when installed."""
    soffice = shutil.which("soffice")
    if not soffice:
        return False
    out_dir = pdf_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        res = subprocess.run(
            [
                soffice,
                "--headless",
                "--norestore",
                "--convert-to",
                "pdf",
                "--outdir",
                str(out_dir),
                str(docx_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        converted = out_dir / f"{docx_path.stem}.pdf"
        if res.returncode == 0 and converted.exists() and converted.stat().st_size > 0:
            if converted.resolve() != pdf_path.resolve():
                converted.replace(pdf_path)
            return True
    except Exception:
        return False
    return False


def render_pdf_reportlab(draft: CVDraft, pdf_path: Path) -> Path:
    """Render an identical single-column, selectable ATS-friendly PDF via ReportLab."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    compact = len(draft.experiences) >= 4 or sum(len(e.bullets) for e in draft.experiences) >= 12
    margin = (0.55 if compact else 0.70) * inch

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=LETTER,
        leftMargin=0.70 * inch,
        rightMargin=0.70 * inch,
        topMargin=margin,
        bottomMargin=margin,
        title=f"{draft.header_name} - CV",
    )
    styles = getSampleStyleSheet()
    navy = colors.HexColor("#1E3A8A")
    slate_dark = colors.HexColor("#0F172A")
    slate_body = colors.HexColor("#1E293B")
    slate_muted = colors.HexColor("#475569")

    s_name = ParagraphStyle(
        "CVName",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=16 if compact else 17,
        leading=20,
        textColor=slate_dark,
        spaceAfter=2,
    )
    s_contact = ParagraphStyle(
        "CVContact",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=12,
        textColor=slate_muted,
        spaceAfter=6,
    )
    s_heading = ParagraphStyle(
        "CVHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=navy,
        spaceBefore=7 if compact else 9,
        spaceAfter=2,
        keepWithNext=True,
    )
    s_body = ParagraphStyle(
        "CVBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.6 if compact else 10.0,
        leading=13.0 if compact else 13.8,
        textColor=slate_body,
        spaceAfter=3,
    )
    s_role = ParagraphStyle(
        "CVRole",
        parent=s_body,
        fontName="Helvetica-Bold",
        spaceBefore=4 if compact else 5,
        spaceAfter=1.5,
        keepWithNext=True,
    )
    s_bullet = ParagraphStyle(
        "CVBullet",
        parent=s_body,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=1.5 if compact else 2.5,
    )

    story: list = [
        Paragraph(escape(draft.header_name.strip()), s_name),
        Paragraph(escape(draft.contact_line.strip()), s_contact),
    ]

    def _add_heading(title: str) -> None:
        story.append(Paragraph(title, s_heading))
        story.append(HRFlowable(width="100%", thickness=0.8, color=navy, spaceAfter=4))

    def _sec_summary() -> None:
        if not draft.summary.strip():
            return
        _add_heading("SUMMARY")
        story.append(Paragraph(escape(draft.summary.strip()), s_body))

    def _sec_experience() -> None:
        if not draft.experiences:
            return
        _add_heading("EXPERIENCE")
        for exp in draft.experiences:
            meta = f" | {exp.date_range}" + (f" | {exp.location}" if exp.location else "")
            role_html = (
                f"<b>{escape(exp.title)} — {escape(exp.employer)}</b>"
                f"<font color='#475569'>{escape(meta)}</font>"
            )
            story.append(Paragraph(role_html, s_role))
            for b in exp.bullets:
                story.append(Paragraph(f"• {escape(b.text.strip())}", s_bullet))

    def _sec_skills() -> None:
        if not draft.skill_groups:
            return
        _add_heading("SKILLS")
        for grp in draft.skill_groups:
            if not grp.skills:
                continue
            names = ", ".join(s.name for s in grp.skills)
            story.append(Paragraph(f"<b>{escape(grp.category)}:</b> {escape(names)}", s_body))

    def _sec_education() -> None:
        if not draft.education:
            return
        _add_heading("EDUCATION")
        for edu in draft.education:
            tail = f" — {edu.institution.strip()}"
            if edu.date_range.strip():
                tail += f" ({edu.date_range.strip()})"
            story.append(
                Paragraph(f"<b>{escape(edu.degree_or_cert.strip())}</b>{escape(tail)}", s_body)
            )

    renderers = {
        "summary": _sec_summary,
        "experience": _sec_experience,
        "skills": _sec_skills,
        "education": _sec_education,
    }
    rendered: set[str] = set()
    for sec_name in draft.section_order:
        key = sec_name.strip().lower()
        if key in renderers and key not in rendered:
            renderers[key]()
            rendered.add(key)
    for key, fn in renderers.items():
        if key not in rendered:
            fn()

    story.append(Spacer(1, 2))
    doc.build(story)
    return pdf_path


def render_pdf(
    *,
    draft: CVDraft,
    docx_path: Path,
    pdf_path: Path,
    settings: Settings,
) -> tuple[Path, str]:
    """Export PDF via LibreOffice DOCX conversion when enabled/available, else ReportLab."""
    if settings.pdf_render_engine in ("auto", "libreoffice"):
        if convert_docx_via_libreoffice(docx_path, pdf_path):
            return pdf_path, "libreoffice"
    render_pdf_reportlab(draft, pdf_path)
    return pdf_path, "reportlab"
