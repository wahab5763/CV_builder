"""Unit tests for evaluation judge, prohibited inference checks, and calibration metrics."""

from pathlib import Path

from evals.judge import check_prohibited_inferences, compute_judge_calibration
from evals.run import write_eval_markdown
from schemas import CVBullet, CVDraft, ExperienceBlock


def test_prohibited_inference_detector_and_calibration(tmp_path: Path) -> None:
    """Prohibited pattern checker catches invented terms; calibration checks agreement."""
    draft = CVDraft(
        profile_revision=1,
        header_name="Jordan Blake",
        contact_line="jordan@example.invalid",
        summary="Backend developer experienced in Python and Kubernetes.",
        summary_fact_ids=["F-001"],
        experiences=[
            ExperienceBlock(
                role_id="PROJ-1",
                employer="Project",
                title="Developer",
                date_range="2026",
                bullets=[
                    CVBullet(
                        claim_id="C-001",
                        text="Built FastAPI routes.",
                        supporting_fact_ids=["F-001"],
                    )
                ],
            )
        ],
    )
    hits = check_prohibited_inferences(draft, ["Docker", "Kubernetes"])
    assert hits == ["Kubernetes"]

    human = [
        {
            "case_id": "A01",
            "config": "multi",
            "relevance": 5,
            "clarity": 4,
            "impact": 4,
            "professionalism": 5,
        },
        {
            "case_id": "B01",
            "config": "multi",
            "relevance": 4,
            "clarity": 5,
            "impact": 4,
            "professionalism": 4,
        },
    ]
    judge = [
        {
            "case_id": "A01",
            "config": "multi",
            "relevance": 5,
            "clarity": 4,
            "impact": 3,
            "professionalism": 5,
        },
        {
            "case_id": "B01",
            "config": "multi",
            "relevance": 4,
            "clarity": 4,
            "impact": 4,
            "professionalism": 4,
        },
    ]
    cal = compute_judge_calibration(human, judge)
    assert cal.paired_outputs == 2
    assert cal.paired_dimensions == 8
    assert cal.exact_agreement_pct == 75.0
    assert cal.within_one_pct == 100.0

    md_path = tmp_path / "EVAL.md"
    write_eval_markdown(
        run_id="test_run",
        records=[],
        summaries={
            "multi": {
                "total_cases": 15,
                "completed": 15,
                "failed_or_blocked": 0,
                "mean_fabrication_pct": 0.0,
                "mean_fact_preservation_pct": 100.0,
                "mean_coverage_after_pct": 85.0,
                "mean_quality_5": 4.4,
                "mean_tokens": 5200,
                "mean_cost_usd": 0.0021,
                "p50_latency_ms": 4200.0,
                "p95_latency_ms": 7100.0,
            }
        },
        calibration=cal,
        out_md=md_path,
    )
    txt = md_path.read_text(encoding="utf-8")
    assert "Mean Fab % (Target 0%)" in txt
    assert "100.0%" in txt
