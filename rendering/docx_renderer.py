"""ATS-friendly single-column DOCX renderer built from a verified CVDraft."""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from schemas import CVDraft

_STANDARD_HEADINGS = {
    "summary": "SUMMARY",
    "experience": "EXPERIENCE",
    "skills": "SKILLS",
    "education": "EDUCATION",
}


def _add_bottom_border(paragraph) -> None:  # type: ignore[no-untyped-def]
    """Add a clean horizontal divider line below section headings without tables."""
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), "1E3A8A")
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def _should_condense(draft: CVDraft) -> bool:
    """Detect dense CVs so spacing tightens to preserve 1-2 page ATS target."""
    total_bullets = sum(len(exp.bullets) for exp in draft.experiences)
    return len(draft.experiences) >= 4 or total_bullets >= 12


def render_docx(draft: CVDraft, output_path: Path) -> Path:
    """Render `draft` to a single-column, selectable, editable ATS-friendly DOCX."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    compact = _should_condense(draft)

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.0 if compact else 10.5)
    normal_style.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    margin_in = 0.55 if compact else 0.70
    for section in doc.sections:
        section.top_margin = Inches(margin_in)
        section.bottom_margin = Inches(margin_in)
        section.left_margin = Inches(0.70)
        section.right_margin = Inches(0.70)

    # Header: Candidate Name + Contact Line (plain paragraphs, never floating boxes)
    name_p = doc.add_paragraph()
    name_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    name_p.paragraph_format.space_before = Pt(0)
    name_p.paragraph_format.space_after = Pt(2)
    name_run = name_p.add_run(draft.header_name.strip())
    name_run.bold = True
    name_run.font.name = "Calibri"
    name_run.font.size = Pt(17 if compact else 18)
    name_run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    contact_p = doc.add_paragraph()
    contact_p.paragraph_format.space_before = Pt(0)
    contact_p.paragraph_format.space_after = Pt(6 if compact else 8)
    contact_run = contact_p.add_run(draft.contact_line.strip())
    contact_run.font.size = Pt(9.5)
    contact_run.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    def _add_section_heading(title: str) -> None:
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(7 if compact else 10)
        h.paragraph_format.space_after = Pt(3)
        h.paragraph_format.keep_with_next = True
        run = h.add_run(title)
        run.bold = True
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        _add_bottom_border(h)

    def _render_summary() -> None:
        if not draft.summary.strip():
            return
        _add_section_heading(_STANDARD_HEADINGS["summary"])
        p = doc.add_paragraph(draft.summary.strip())
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)

    def _render_experience() -> None:
        if not draft.experiences:
            return
        _add_section_heading(_STANDARD_HEADINGS["experience"])
        for exp in draft.experiences:
            role_p = doc.add_paragraph()
            role_p.paragraph_format.space_before = Pt(4 if compact else 6)
            role_p.paragraph_format.space_after = Pt(1.5)
            role_p.paragraph_format.keep_with_next = True

            title_run = role_p.add_run(f"{exp.title} — {exp.employer}")
            title_run.bold = True
            title_run.font.size = Pt(10.5)

            meta_text = f" | {exp.date_range}"
            if exp.location:
                meta_text += f" | {exp.location}"
            meta_run = role_p.add_run(meta_text)
            meta_run.font.size = Pt(9.5)
            meta_run.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

            for bullet in exp.bullets:
                bp = doc.add_paragraph(style="List Bullet")
                bp.paragraph_format.space_before = Pt(0)
                bp.paragraph_format.space_after = Pt(1.5 if compact else 2.5)
                bp.add_run(bullet.text.strip())

    def _render_skills() -> None:
        if not draft.skill_groups:
            return
        _add_section_heading(_STANDARD_HEADINGS["skills"])
        for grp in draft.skill_groups:
            if not grp.skills:
                continue
            sp = doc.add_paragraph()
            sp.paragraph_format.space_before = Pt(0)
            sp.paragraph_format.space_after = Pt(2)
            cat_run = sp.add_run(f"{grp.category}: ")
            cat_run.bold = True
            sp.add_run(", ".join(s.name for s in grp.skills))

    def _render_education() -> None:
        if not draft.education:
            return
        _add_section_heading(_STANDARD_HEADINGS["education"])
        for edu in draft.education:
            ep = doc.add_paragraph()
            ep.paragraph_format.space_before = Pt(1)
            ep.paragraph_format.space_after = Pt(2)
            deg_run = ep.add_run(edu.degree_or_cert.strip())
            deg_run.bold = True
            tail = f" — {edu.institution.strip()}"
            if edu.date_range.strip():
                tail += f" ({edu.date_range.strip()})"
            ep.add_run(tail)

    renderers = {
        "summary": _render_summary,
        "experience": _render_experience,
        "skills": _render_skills,
        "education": _render_education,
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

    doc.save(str(output_path))
    return output_path
