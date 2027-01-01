"""Unit tests for single-source ATS DOCX/PDF rendering and post-render file verification."""

from pathlib import Path

from config import Settings
from rendering.bundle import export_verified_bundle
from schemas import CVBullet, CVDraft, EducationBlock, ExperienceBlock, SkillEntry, SkillGroup


def test_export_verified_bundle_generates_identical_ats_docx_and_pdf(tmp_path: Path) -> None:
    """Both DOCX and PDF open cleanly, contain selectable verified sections, and avoid tables."""
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'r.db'}",
        files_storage_dir=tmp_path / "rfiles",
        pdf_render_engine="reportlab",
    )
    draft = CVDraft(
        profile_revision=1,
        header_name="Jordan Blake",
        contact_line="jordan.blake@example.invalid | Austin, TX",
        summary="Python developer experienced in building FastAPI REST APIs and pytest suites.",
        summary_fact_ids=["F-001"],
        experiences=[
            ExperienceBlock(
                role_id="ROLE-1",
                employer="Northwind Logistics",
                title="Backend Developer",
                date_range="Jan 2023 - Present",
                bullets=[
                    CVBullet(
                        claim_id="C-001",
                        text="Built two invoice endpoints using Python and FastAPI.",
                        supporting_fact_ids=["F-001"],
                    ),
                    CVBullet(
                        claim_id="C-002",
                        text="Tested API routes with pytest.",
                        supporting_fact_ids=["F-002"],
                    ),
                ],
            )
        ],
        skill_groups=[
            SkillGroup(
                category="Backend",
                skills=[
                    SkillEntry(name="Python", supporting_fact_ids=["F-001"]),
                    SkillEntry(name="FastAPI", supporting_fact_ids=["F-001"]),
                    SkillEntry(name="pytest", supporting_fact_ids=["F-002"]),
                ],
            )
        ],
        education=[
            EducationBlock(
                institution="State Tech University",
                degree_or_cert="B.Sc. Computer Science",
                date_range="2018 - 2022",
                supporting_fact_ids=["F-003"],
            )
        ],
    )

    artifacts, audit, engine = export_verified_bundle(
        session_id="sess_render_1",
        draft=draft,
        session_dir=tmp_path / "sess_render_1",
        settings=cfg,
    )
    assert engine == "reportlab"
    assert audit.passed is True
    assert audit.pdf_page_count == 1
    assert len(artifacts) == 2
    assert {a.format for a in artifacts} == {"pdf", "docx"}

    for required in [
        "Jordan Blake",
        "Northwind Logistics",
        "FastAPI",
        "State Tech University",
        "SUMMARY",
        "EXPERIENCE",
        "SKILLS",
        "EDUCATION",
    ]:
        assert required.lower() in audit.docx_text.lower()
        assert required.lower() in audit.pdf_text.lower()
