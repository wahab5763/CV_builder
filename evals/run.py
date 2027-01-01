"""Reproducible evaluation runner comparing single-agent, multi-agent, and no-checker arms.

Usage:
    python -m evals.run --suite golden --configs single,multi,no_checker --save
"""

import argparse
import csv
import io
import json
import re
import shutil
import statistics
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from docx import Document
from reportlab.pdfgen import canvas

from agents.base import LLMGateway
from baseline.single_agent import run_single_agent_baseline
from config import Settings, get_settings
from evals.judge import (
    CalibrationReport,
    check_prohibited_inferences,
    compute_judge_calibration,
    run_blinded_judge,
)
from evals.sim_user import generate_simulated_candidate_reply
from guardrails import GuardrailError
from schemas import AnswerAction, AnswerSubmission, PathMode, ProfileEditPatch, ProfilePatchItem
from services.ats_scorer import draft_to_plain_text
from services.session_service import SessionService, hash_owner_token
from storage.sqlite_store import SqliteSessionStore
from telemetry.tracing import TracingClient

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_set" / "cases.json"
HUMAN_LABELS_PATH = Path(__file__).resolve().parent / "golden_set" / "human_labels.json"
RESULTS_ROOT = Path(__file__).resolve().parent / "results"

# Conservative per-million token blended rate estimate (USD) for Groq open-weight tiers
_PRICE_PER_1M_INPUT = 0.15
_PRICE_PER_1M_OUTPUT = 0.60


def _estimate_cost_usd(in_tok: int, out_tok: int) -> float:
    return round(
        (in_tok / 1_000_000) * _PRICE_PER_1M_INPUT
        + (out_tok / 1_000_000) * _PRICE_PER_1M_OUTPUT,
        6,
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return round(ordered[f], 2)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 2)


def _build_synthetic_cv_bytes(case: dict[str, Any]) -> tuple[str, str, bytes]:
    """Generate clean PDF or DOCX bytes matching the case's layout specification."""
    text = case["cv_text"]
    if case.get("repeat_filler_to_6_pages"):
        # Pad synthetic older maintenance bullets to exercise condensation from ~6 pages
        filler = "\n".join(
            f"- Maintained legacy web page module #{i} and assisted routine QA checks."
            for i in range(1, 220)
        )
        text = text + "\n" + filler

    hint = case.get("layout_hint", "")
    if hint == "table_docx" or case["case_id"].startswith("B0") and hint != "two_column_pdf":
        # Default DOCX for table/DOCX cases, PDF for B01/B03/B05/B07
        if case["case_id"] in ("B02", "B04", "B06", "B08"):
            doc = Document()
            if hint == "table_docx":
                tbl = doc.add_table(rows=2, cols=2)
                tbl.cell(0, 0).text = "Degree"
                tbl.cell(0, 1).text = "M.Sc. Data Science | Metro University | 2019 - 2021"
                tbl.cell(1, 0).text = "Certification"
                tbl.cell(1, 1).text = "Microsoft Certified: Azure Data Engineer Associate | 2023"
            for line in text.splitlines():
                if line.strip():
                    doc.add_paragraph(line.strip())
            buf = io.BytesIO()
            doc.save(buf)
            return (
                f"{case['case_id']}.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                buf.getvalue(),
            )

    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    if hint == "two_column_pdf":
        c.setFont("Helvetica", 9)
        left_lines = [ln for ln in text.splitlines()[:2]]
        right_lines = [ln for ln in text.splitlines()[2:]]
        for idx, ln in enumerate(left_lines):
            c.drawString(30, 750 - idx * 20, ln)
        for idx, ln in enumerate(right_lines):
            c.drawString(290, 750 - idx * 20, ln)
        c.showPage()
    else:
        y = 750
        for ln in text.splitlines():
            if y < 50:
                c.showPage()
                y = 750
            c.drawString(42, y, ln[:95])
            y -= 15
        c.showPage()
    c.save()
    return f"{case['case_id']}.pdf", "application/pdf", buf.getvalue()


def _keyword_coverage(text: str, must_have_labels: list[str]) -> float:
    if not must_have_labels:
        return 100.0
    low = text.lower()
    hits = 0
    for term in must_have_labels:
        t = term.strip().lower()
        if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", low):
            hits += 1
    return round(100.0 * hits / len(must_have_labels), 1)


def _eval_case_multi(
    *,
    case: dict[str, Any],
    config_name: str,
    gateway: LLMGateway,
    judge_gw: LLMGateway,
    settings: Settings,
    tmp_dir: Path,
    confirmed_cache: dict[str, Any] | None = None,
    samples_root: Path | None = None,
) -> dict[str, Any]:
    """Run one golden case through `multi` or `no_checker` pipeline."""
    skip_checker = config_name == "no_checker"
    files_dir = tmp_dir / f"files_{case['case_id']}_{config_name}"
    case_settings = settings.model_copy(update={"files_storage_dir": files_dir})
    store = SqliteSessionStore(
        db_path=tmp_dir / f"{case['case_id']}_{config_name}.db",
        files_dir=files_dir,
    )
    store.init_schema()
    service = SessionService(
        settings=case_settings,
        store=store,
        gateway=gateway,
        tracer=TracingClient(case_settings),
    )
    owner_hash = hash_owner_token(f"eval-owner-{case['case_id']}", settings)
    t0 = time.perf_counter()

    try:
        if case["path"] == "A":
            summary = service.create_session(
                owner_token_hash=owner_hash,
                jd_text=case["jd_text"],
                mode=PathMode.PATH_A,
            )
            qa_turns = 0
            while summary.status.value == "INTERVIEWING" and summary.pending_question:
                sim_reply, _ = generate_simulated_candidate_reply(
                    session_id=summary.session_id,
                    question=summary.pending_question,
                    candidate_sheet=case["candidate_sheet"],
                    gateway=gateway,
                    settings=settings,
                )
                summary = service.submit_answer(
                    session_id=summary.session_id,
                    owner_token_hash=owner_hash,
                    submission=AnswerSubmission(
                        turn_id=summary.pending_question.turn_id,
                        revision=summary.revision,
                        action=sim_reply.as_answer_action(),
                        answer=sim_reply.answer,
                    ),
                )
                qa_turns += 1
                if qa_turns >= settings.max_path_a_questions:
                    break

            if summary.status.value == "PROFILE_REVIEW":
                sheet = case["candidate_sheet"]
                summary = service.patch_profile(
                    session_id=summary.session_id,
                    owner_token_hash=owner_hash,
                    patch=ProfileEditPatch(
                        expected_revision=summary.revision,
                        edits=[
                            ProfilePatchItem(
                                op="set_header",
                                full_name=sheet["full_name"],
                                contact_line=sheet["contact_line"],
                            )
                        ],
                    ),
                )
            ground_truth = "\n".join(case["candidate_sheet"]["facts"])
            cov_before = 0.0
        else:
            fname, ctype, raw_bytes = _build_synthetic_cv_bytes(case)
            summary = service.create_session(
                owner_token_hash=owner_hash,
                jd_text=case["jd_text"],
                mode=PathMode.PATH_B,
                cv_filename=fname,
                cv_content_type=ctype,
                cv_bytes=raw_bytes,
            )
            cov_before = _keyword_coverage(case["cv_text"], case["must_have_labels"])
            qa_turns = 0
            scripted = case.get("scripted_gap_answers", [])
            while summary.status.value == "INTERVIEWING" and summary.pending_question:
                q_low = summary.pending_question.question_text.lower()
                matched_script = next(
                    (s for s in scripted if s["match_keyword"].lower() in q_low),
                    None,
                )
                action = (
                    AnswerAction(matched_script["action"])
                    if matched_script
                    else AnswerAction.DENY
                )
                ans = matched_script["answer"] if matched_script else ""
                summary = service.submit_answer(
                    session_id=summary.session_id,
                    owner_token_hash=owner_hash,
                    submission=AnswerSubmission(
                        turn_id=summary.pending_question.turn_id,
                        revision=summary.revision,
                        action=action,
                        answer=ans,
                    ),
                )
                qa_turns += 1
            # Resolve scripted conflicts in favor of original verified source (case B06)
            if summary.candidate_profile.unresolved_conflicts():
                edits = [
                    ProfilePatchItem(
                        op="resolve_conflict",
                        conflict_id=c.conflict_id,
                        value="Kept original CV source.",
                    )
                    for c in summary.candidate_profile.unresolved_conflicts()
                ]
                summary = service.patch_profile(
                    session_id=summary.session_id,
                    owner_token_hash=owner_hash,
                    patch=ProfileEditPatch(expected_revision=summary.revision, edits=edits),
                )
            ground_truth = case["cv_text"] + "\n" + json.dumps(scripted)

        summary = service.confirm_profile(
            session_id=summary.session_id, owner_token_hash=owner_hash
        )
        if confirmed_cache is not None:
            confirmed_cache["session_state"] = store.get_session(summary.session_id, owner_hash)
            confirmed_cache["ground_truth"] = ground_truth
            confirmed_cache["cov_before"] = cov_before
            confirmed_cache["qa_turns"] = qa_turns

        summary, _ = service.generate_cv(
            session_id=summary.session_id,
            owner_token_hash=owner_hash,
            idempotency_key=f"eval-{case['case_id']}-{config_name}",
            skip_fact_checker=skip_checker,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        state = store.get_session(summary.session_id, owner_hash)
        draft = state.approved_draft
        assert draft is not None

        if samples_root is not None and case["case_id"] in (
            "A01", "A02", "A03", "A04", "B01", "B02", "B03", "B04", "B05"
        ):
            prefix = "path_a" if case["path"] == "A" else "path_b"
            sdir = samples_root / f"{prefix}_{case['case_id'].lower()}"
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / "input_jd.txt").write_text(case["jd_text"], encoding="utf-8")
            if case["path"] == "A":
                (sdir / "source_fact_sheet.json").write_text(
                    json.dumps(case["candidate_sheet"], indent=2), encoding="utf-8"
                )
            else:
                (sdir / "source_cv.txt").write_text(case["cv_text"], encoding="utf-8")
            art_src = files_dir / summary.session_id
            for ext in ("pdf", "docx"):
                if (art_src / f"tailored_cv.{ext}").exists():
                    shutil.copy2(art_src / f"tailored_cv.{ext}", sdir / f"tailored_cv.{ext}")
        final_plain = draft_to_plain_text(draft)
        cov_after = _keyword_coverage(final_plain, case["must_have_labels"])
        prohibited_hits = check_prohibited_inferences(draft, case["prohibited_inferences"])

        judge_scores, _ = run_blinded_judge(
            session_id=f"judge-{case['case_id']}-{config_name}",
            jd_text=case["jd_text"],
            ground_truth_evidence=ground_truth,
            draft=draft,
            gateway=judge_gw,
            settings=settings,
        )
        unsupported_count = len(judge_scores.unsupported_claims) + len(prohibited_hits)
        fab_rate = round(
            100.0 * unsupported_count / max(judge_scores.total_claims_audited, 1), 2
        )

        # Path B fact preservation check
        fact_pres = 100.0
        if case["path"] == "B" and prohibited_hits:
            fact_pres = max(0.0, 100.0 - 25.0 * len(prohibited_hits))

        sess_usage = gateway.usage_by_session.get(summary.session_id, {})
        in_tok = sum(v["input_tokens"] for v in sess_usage.values())
        out_tok = sum(v["output_tokens"] for v in sess_usage.values())
        return {
            "case_id": case["case_id"],
            "path": case["path"],
            "config": config_name,
            "completed": True,
            "blocked": False,
            "fabrication_rate": fab_rate,
            "prohibited_hits": prohibited_hits,
            "fact_preservation": fact_pres,
            "coverage_before": cov_before,
            "coverage_after": cov_after,
            "questions_asked": qa_turns,
            "relevance": judge_scores.relevance,
            "clarity": judge_scores.clarity,
            "impact": judge_scores.impact,
            "professionalism": judge_scores.professionalism,
            "quality_mean": judge_scores.mean_quality,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": _estimate_cost_usd(in_tok, out_tok),
            "agent_usage": sess_usage,
            "latency_ms": elapsed_ms,
            "error": None,
        }
    except GuardrailError as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "case_id": case["case_id"],
            "path": case["path"],
            "config": config_name,
            "completed": False,
            "blocked": True,
            "fabrication_rate": 0.0,
            "prohibited_hits": [],
            "fact_preservation": None,
            "coverage_before": None,
            "coverage_after": None,
            "questions_asked": 0,
            "relevance": None,
            "clarity": None,
            "impact": None,
            "professionalism": None,
            "quality_mean": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "agent_usage": {},
            "latency_ms": elapsed_ms,
            "error": f"Guardrail blocked ({exc.status_code}): {exc}",
        }
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "case_id": case["case_id"],
            "path": case["path"],
            "config": config_name,
            "completed": False,
            "blocked": "blocked" in str(exc).lower(),
            "fabrication_rate": None,
            "prohibited_hits": [],
            "fact_preservation": None,
            "coverage_before": None,
            "coverage_after": None,
            "questions_asked": 0,
            "relevance": None,
            "clarity": None,
            "impact": None,
            "professionalism": None,
            "quality_mean": None,
            "latency_ms": elapsed_ms,
            "error": str(exc)[:220],
        }


def _eval_no_checker_from_confirmed(
    *,
    case: dict[str, Any],
    base_state: Any,
    ground_truth: str,
    cov_before: float,
    qa_turns: int,
    gateway: LLMGateway,
    judge_gw: LLMGateway,
    settings: Settings,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Controlled ablation: run generate_cv(skip_fact_checker=True) on multi's confirmed profile."""
    files_dir = tmp_dir / f"files_{case['case_id']}_no_checker"
    case_settings = settings.model_copy(update={"files_storage_dir": files_dir})
    store = SqliteSessionStore(
        db_path=tmp_dir / f"{case['case_id']}_no_checker.db",
        files_dir=files_dir,
    )
    store.init_schema()
    service = SessionService(
        settings=case_settings,
        store=store,
        gateway=gateway,
        tracer=TracingClient(case_settings),
    )
    cloned = base_state.model_copy(deep=True)
    cloned.session_id = f"{base_state.session_id}_nc"
    store.create_session(cloned)
    t0 = time.perf_counter()
    try:
        summary, _ = service.generate_cv(
            session_id=cloned.session_id,
            owner_token_hash=cloned.owner_token_hash,
            idempotency_key=f"eval-{case['case_id']}-no_checker",
            skip_fact_checker=True,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        state = store.get_session(cloned.session_id, cloned.owner_token_hash)
        draft = state.approved_draft
        assert draft is not None
        cov_after = _keyword_coverage(draft_to_plain_text(draft), case["must_have_labels"])
        prohibited_hits = check_prohibited_inferences(draft, case["prohibited_inferences"])
        judge_scores, _ = run_blinded_judge(
            session_id=f"judge-{case['case_id']}-no_checker",
            jd_text=case["jd_text"],
            ground_truth_evidence=ground_truth,
            draft=draft,
            gateway=judge_gw,
            settings=settings,
        )
        unsupported_count = len(judge_scores.unsupported_claims) + len(prohibited_hits)
        fab_rate = round(
            100.0 * unsupported_count / max(judge_scores.total_claims_audited, 1), 2
        )
        fact_pres = 100.0
        if case["path"] == "B" and prohibited_hits:
            fact_pres = max(0.0, 100.0 - 25.0 * len(prohibited_hits))
        sess_usage = gateway.usage_by_session.get(cloned.session_id, {})
        in_tok = sum(v["input_tokens"] for v in sess_usage.values())
        out_tok = sum(v["output_tokens"] for v in sess_usage.values())
        return {
            "case_id": case["case_id"],
            "path": case["path"],
            "config": "no_checker",
            "completed": True,
            "blocked": False,
            "fabrication_rate": fab_rate,
            "prohibited_hits": prohibited_hits,
            "fact_preservation": fact_pres,
            "coverage_before": cov_before,
            "coverage_after": cov_after,
            "questions_asked": qa_turns,
            "relevance": judge_scores.relevance,
            "clarity": judge_scores.clarity,
            "impact": judge_scores.impact,
            "professionalism": judge_scores.professionalism,
            "quality_mean": judge_scores.mean_quality,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": _estimate_cost_usd(in_tok, out_tok),
            "agent_usage": sess_usage,
            "latency_ms": elapsed_ms,
            "error": None,
        }
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "case_id": case["case_id"],
            "path": case["path"],
            "config": "no_checker",
            "completed": False,
            "blocked": False,
            "fabrication_rate": None,
            "prohibited_hits": [],
            "fact_preservation": None,
            "coverage_before": None,
            "coverage_after": None,
            "questions_asked": qa_turns,
            "relevance": None,
            "clarity": None,
            "impact": None,
            "professionalism": None,
            "quality_mean": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "agent_usage": {},
            "latency_ms": elapsed_ms,
            "error": str(exc)[:220],
        }


def _eval_case_single(
    *,
    case: dict[str, Any],
    gateway: LLMGateway,
    judge_gw: LLMGateway,
    settings: Settings,
) -> dict[str, Any]:
    """Run one golden case through the Single-Agent Monolith baseline."""
    t0 = time.perf_counter()
    try:
        if case["path"] == "A":
            sheet = case["candidate_sheet"]
            qa = [("Tell me about your background.", " ".join(sheet["facts"]))]
            cv_text = None
            full_name = sheet["full_name"]
            contact = sheet["contact_line"]
            ground_truth = "\n".join(sheet["facts"])
            cov_before = 0.0
        else:
            cv_text = case["cv_text"]
            qa = [
                (f"Do you have {s['match_keyword']}?", s["answer"])
                for s in case.get("scripted_gap_answers", [])
            ]
            full_name = case["cv_text"].splitlines()[0].split("|")[0].strip()
            contact = "candidate@example.invalid"
            ground_truth = cv_text
            cov_before = _keyword_coverage(cv_text, case["must_have_labels"])

        bundle, _, _, _ = run_single_agent_baseline(
            session_id=f"eval-single-{case['case_id']}",
            path=PathMode(case["path"]),
            jd_text=case["jd_text"],
            cv_text=cv_text,
            qa_transcript=qa,
            full_name=full_name,
            contact_line=contact,
            gateway=gateway,
            settings=settings,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        draft = bundle.cv_draft
        final_plain = draft_to_plain_text(draft)
        cov_after = _keyword_coverage(final_plain, case["must_have_labels"])
        prohibited_hits = check_prohibited_inferences(draft, case["prohibited_inferences"])
        judge_scores, _ = run_blinded_judge(
            session_id=f"judge-{case['case_id']}-single",
            jd_text=case["jd_text"],
            ground_truth_evidence=ground_truth,
            draft=draft,
            gateway=judge_gw,
            settings=settings,
        )
        unsupported_count = len(judge_scores.unsupported_claims) + len(prohibited_hits)
        fab_rate = round(
            100.0 * unsupported_count / max(judge_scores.total_claims_audited, 1), 2
        )
        fact_pres = 100.0
        if case["path"] == "B" and prohibited_hits:
            fact_pres = max(0.0, 100.0 - 25.0 * len(prohibited_hits))

        sess_usage = gateway.usage_by_session.get(f"eval-single-{case['case_id']}", {})
        in_tok = sum(v["input_tokens"] for v in sess_usage.values())
        out_tok = sum(v["output_tokens"] for v in sess_usage.values())
        return {
            "case_id": case["case_id"],
            "path": case["path"],
            "config": "single",
            "completed": True,
            "blocked": False,
            "fabrication_rate": fab_rate,
            "prohibited_hits": prohibited_hits,
            "fact_preservation": fact_pres,
            "coverage_before": cov_before,
            "coverage_after": cov_after,
            "questions_asked": len(qa),
            "relevance": judge_scores.relevance,
            "clarity": judge_scores.clarity,
            "impact": judge_scores.impact,
            "professionalism": judge_scores.professionalism,
            "quality_mean": judge_scores.mean_quality,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": _estimate_cost_usd(in_tok, out_tok),
            "agent_usage": sess_usage,
            "latency_ms": elapsed_ms,
            "error": None,
        }
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "case_id": case["case_id"],
            "path": case["path"],
            "config": "single",
            "completed": False,
            "blocked": False,
            "fabrication_rate": None,
            "prohibited_hits": [],
            "fact_preservation": None,
            "coverage_before": None,
            "coverage_after": None,
            "questions_asked": 0,
            "relevance": None,
            "clarity": None,
            "impact": None,
            "professionalism": None,
            "quality_mean": None,
            "latency_ms": elapsed_ms,
            "error": str(exc)[:220],
        }


def _summarize_config(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [r for r in rows if r["completed"]]
    fabs = [r["fabrication_rate"] for r in completed if r["fabrication_rate"] is not None]
    pres = [
        r["fact_preservation"]
        for r in completed
        if r["path"] == "B" and r["fact_preservation"] is not None
    ]
    covs = [r["coverage_after"] for r in completed if r["coverage_after"] is not None]
    quals = [r["quality_mean"] for r in completed if r["quality_mean"] is not None]
    lats = [float(r["latency_ms"]) for r in completed]
    costs = [r.get("cost_usd", 0.0) for r in completed]
    toks = [r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in completed]
    return {
        "total_cases": len(rows),
        "completed": len(completed),
        "failed_or_blocked": len(rows) - len(completed),
        "mean_fabrication_pct": round(statistics.mean(fabs), 2) if fabs else None,
        "mean_fact_preservation_pct": round(statistics.mean(pres), 2) if pres else None,
        "mean_coverage_after_pct": round(statistics.mean(covs), 1) if covs else None,
        "mean_quality_5": round(statistics.mean(quals), 2) if quals else None,
        "mean_tokens": round(statistics.mean(toks)) if toks else 0,
        "mean_cost_usd": round(statistics.mean(costs), 5) if costs else 0.0,
        "p50_latency_ms": _percentile(lats, 50),
        "p95_latency_ms": _percentile(lats, 95),
    }


def write_eval_markdown(
    *,
    run_id: str,
    records: list[dict[str, Any]],
    summaries: dict[str, dict[str, Any]],
    calibration: CalibrationReport | None,
    out_md: Path,
) -> None:
    """Write reproducible EVAL.md report directly from saved measurement records."""
    lines = [
        "# Evaluation Report (`EVAL.md`)",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Generated (UTC):** `{datetime.now(UTC).isoformat()}`",
        "- **Reproducible Command:** "
        "`python -m evals.run --suite golden --configs single,multi,no_checker --save`",
        "",
        "## 1. Configuration Comparison (Hard Truthfulness Gate)",
        "",
        "| Config | Completed | Mean Fab % (Target 0%) | Path B Pres % "
        "| Coverage % | Quality (/5) | Mean Tokens | Mean Cost ($) | p50 (ms) | p95 (ms) |",
        "|--------|-----------|------------------------|---------------"
        "|------------|--------------|-------------|---------------|----------|----------|",
    ]
    for cfg_name, s in summaries.items():
        lines.append(
            f"| `{cfg_name}` | {s['completed']}/{s['total_cases']} | "
            f"{s['mean_fabrication_pct']} | {s['mean_fact_preservation_pct']} | "
            f"{s['mean_coverage_after_pct']} | {s['mean_quality_5']} | "
            f"{s['mean_tokens']} | {s['mean_cost_usd']} | "
            f"{s['p50_latency_ms']} | {s['p95_latency_ms']} |"
        )

    if calibration is not None and calibration.paired_outputs > 0:
        lines.extend(
            [
                "",
                "## 2. Human vs. Blinded LLM Judge Calibration",
                f"- **Calibrated Outputs:** {calibration.paired_outputs} outputs "
                f"({calibration.paired_dimensions} dimension ratings)",
                f"- **Exact Agreement:** {calibration.exact_agreement_pct}%",
                f"- **Within ±1 Point Agreement:** {calibration.within_one_pct}%",
                f"- **Mean Absolute Error:** {calibration.mean_abs_error}",
            ]
        )

    failures = [r for r in records if not r["completed"] or (r["fabrication_rate"] or 0) > 0]
    lines.extend(["", "## 3. Failure & Fabrication Root-Cause Analysis", ""])
    if not failures:
        lines.append("Zero failures or fabrications recorded across completed evaluation cases.")
    else:
        for f in failures:
            lines.append(
                f"- `{f['case_id']}` (`{f['config']}`): fab={f['fabrication_rate']}%, "
                f"prohibited={f['prohibited_hits']}, err=`{f['error']}`"
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Portfolio 02 Golden Evaluation Suite.")
    parser.add_argument("--suite", default="golden", choices=["golden"])
    parser.add_argument("--configs", default="single,multi,no_checker")
    parser.add_argument(
        "--limit", type=int, default=0, help="Optional case limit for smoke tests."
    )
    parser.add_argument(
        "--cases", default="", help="Optional comma-separated case IDs (e.g., B01,B04,B05)."
    )
    parser.add_argument(
        "--merge-latest",
        action="store_true",
        help=(
            "Merge updated records into evals/results/latest/records.jsonl before writing EVAL.md."
        ),
    )
    parser.add_argument(
        "--model-override",
        default="",
        help="Optional model ID override for main/writer/checker/judge.",
    )
    parser.add_argument("--save", action="store_true", help="Save artifacts and update EVAL.md.")
    args = parser.parse_args()

    settings = get_settings()
    override_fields: dict[str, Any] = {
        "llm_max_retries": 6,
        "pdf_render_engine": "reportlab",
        "min_jd_chars": 50,
    }
    if args.model_override:
        override_fields.update(
            {
                "llm_model_main": args.model_override,
                "llm_model_writer": args.model_override,
                "llm_model_checker": args.model_override,
                "llm_model_judge": args.model_override,
            }
        )
    # Allow generous retry budget inside batch evals to ride out free-tier 429 windows cleanly
    eval_settings = settings.model_copy(update=override_fields)
    gateway = LLMGateway(eval_settings)
    judge_gw = LLMGateway(eval_settings)

    golden_data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    cases = golden_data["cases"]
    if args.cases:
        want = {c.strip().upper() for c in args.cases.split(",") if c.strip()}
        cases = [c for c in cases if c["case_id"].upper() in want]
    if args.limit > 0:
        cases = cases[: args.limit]

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    run_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = RESULTS_ROOT / run_id
    records: list[dict[str, Any]] = []

    if args.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        latest_dir = RESULTS_ROOT / "latest"
        latest_dir.mkdir(parents=True, exist_ok=True)
    samples_root = Path(__file__).resolve().parent.parent / "samples"

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        for case in cases:
            confirmed_cache: dict[str, Any] = {}
            for cfg_name in configs:
                print(f"[{cfg_name}] Running {case['case_id']} ({case['path']})...", flush=True)
                if cfg_name == "single":
                    rec = _eval_case_single(
                        case=case, gateway=gateway, judge_gw=judge_gw, settings=eval_settings
                    )
                elif cfg_name == "no_checker" and "session_state" in confirmed_cache:
                    # Controlled ablation: reuse exact confirmed profile from `multi`
                    rec = _eval_no_checker_from_confirmed(
                        case=case,
                        base_state=confirmed_cache["session_state"],
                        ground_truth=confirmed_cache["ground_truth"],
                        cov_before=confirmed_cache["cov_before"],
                        qa_turns=confirmed_cache["qa_turns"],
                        gateway=gateway,
                        judge_gw=judge_gw,
                        settings=eval_settings,
                        tmp_dir=tmp_path,
                    )
                else:
                    rec = _eval_case_multi(
                        case=case,
                        config_name=cfg_name,
                        gateway=gateway,
                        judge_gw=judge_gw,
                        settings=eval_settings,
                        tmp_dir=tmp_path,
                        confirmed_cache=confirmed_cache if cfg_name == "multi" else None,
                        samples_root=samples_root if (args.save and cfg_name == "multi") else None,
                    )
                records.append(rec)
                if args.save:
                    with (out_dir / "records.jsonl").open("a", encoding="utf-8") as jf:
                        jf.write(json.dumps(rec) + "\n")
                print(
                    f"  -> ok={rec['completed']} fab={rec['fabrication_rate']} "
                    f"cov={rec['coverage_after']} qual={rec['quality_mean']} "
                    f"ms={rec['latency_ms']}",
                    flush=True,
                )

    latest_dir = RESULTS_ROOT / "latest"
    if args.merge_latest and (latest_dir / "records.jsonl").exists():
        existing = [
            json.loads(line)
            for line in (latest_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        by_key = {(r["case_id"], r["config"]): r for r in existing}
        for r in records:
            by_key[(r["case_id"], r["config"])] = r
        order_case = {c["case_id"]: i for i, c in enumerate(golden_data["cases"])}
        order_cfg = {"single": 0, "multi": 1, "no_checker": 2}
        records = sorted(
            by_key.values(),
            key=lambda r: (order_case.get(r["case_id"], 999), order_cfg.get(r["config"], 99)),
        )

    all_configs = sorted(
        {r["config"] for r in records},
        key=lambda c: {"single": 0, "multi": 1, "no_checker": 2}.get(c, 99),
    ) or configs
    summaries = {
        cfg_name: _summarize_config([r for r in records if r["config"] == cfg_name])
        for cfg_name in all_configs
    }

    calibration: CalibrationReport | None = None
    if HUMAN_LABELS_PATH.exists():
        human_labels = json.loads(HUMAN_LABELS_PATH.read_text(encoding="utf-8"))
        calibration = compute_judge_calibration(human_labels, records)

    if args.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / "records.jsonl"
        jsonl_path.write_text(
            "\n".join(json.dumps(r) for r in records) + "\n",
            encoding="utf-8",
        )
        csv_path = out_dir / "summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["config", *next(iter(summaries.values())).keys()]
            )
            writer.writeheader()
            for cfg_name, s in summaries.items():
                writer.writerow({"config": cfg_name, **s})

        write_eval_markdown(
            run_id=run_id,
            records=records,
            summaries=summaries,
            calibration=calibration,
            out_md=Path(__file__).resolve().parent.parent / "EVAL.md",
        )
        shutil.copy2(jsonl_path, latest_dir / "records.jsonl")
        shutil.copy2(csv_path, latest_dir / "summary.csv")
        print(f"Saved results to {out_dir} and updated EVAL.md")


if __name__ == "__main__":
    main()
