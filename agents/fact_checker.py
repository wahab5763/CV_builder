"""Independent Fact-Checker Agent (Agent 5) combining code locks + blind LLM audit."""

from pydantic import Field

from agents.base import LLMGateway, load_prompt
from config import Settings
from schemas import (
    CandidateProfile,
    ClaimVerdict,
    ClaimVerdictStatus,
    CVDraft,
    FactCheckReport,
    PathMode,
    StrictModel,
)
from services.verifier_locks import run_deterministic_locks


class LLMFactVerdicts(StrictModel):
    """Structured semantic entailment verdicts returned by the blind LLM Fact-Checker."""

    verdicts: list[ClaimVerdict] = Field(default_factory=list)


def run_fact_checker(
    *,
    session_id: str,
    attempt: int,
    path: PathMode,
    draft: CVDraft,
    profile: CandidateProfile,
    gateway: LLMGateway,
    settings: Settings,
) -> tuple[FactCheckReport, dict[str, int]]:
    """Verify every claim in `draft` against `profile` independently of the Writer."""
    # Layer 1: Programmatic code locks (fact IDs, numeric values, cross-role & immutable locks)
    det_verdicts = run_deterministic_locks(draft=draft, profile=profile, path=path)
    det_map = {v.claim_id: v for v in det_verdicts}

    # Layer 2: Blind LLM semantic entailment check (only CONFIRMED_FACTS + CVDraft, zero JD)
    system_prompt = load_prompt("fact_checker_v1.txt")
    confirmed_block = "\n".join(
        f"- {f.fact_id} (role={f.role_id or 'GENERAL'}, cat={f.category.value}): "
        f"val=\"{f.raw_value}\" | excerpt=\"{f.verbatim_excerpt}\""
        for f in profile.confirmed_facts()
    )
    claims_lines = [f"- SUMMARY (cited={draft.summary_fact_ids}): {draft.summary}"]
    for exp in draft.experiences:
        claims_lines.append(
            f"- EXP_HEADER [{exp.role_id}]: {exp.title} at {exp.employer} ({exp.date_range})"
        )
        for b in exp.bullets:
            claims_lines.append(
                f"- {b.claim_id} [role={exp.role_id}] (cited={b.supporting_fact_ids}): {b.text}"
            )
    for grp, entries in draft.skills_grouped.items():
        for idx, s in enumerate(entries, start=1):
            claims_lines.append(
                f"- SKILL-{grp}-{idx} (cited={s.supporting_fact_ids}): {s.name}"
            )

    user_prompt = (
        f"CONFIRMED_FACTS:\n{confirmed_block}\n\n"
        f"CV_DRAFT CLAIMS TO VERIFY:\n" + "\n".join(claims_lines)
    )

    llm_out, usage = gateway.invoke_structured(
        session_id=session_id,
        agent_name="fact_checker",
        model_name=settings.llm_model_checker,
        temperature=0.0,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=LLMFactVerdicts,
    )

    # Merge deterministic failures + LLM semantic failures (strictest verdict wins)
    merged: dict[str, ClaimVerdict] = dict(det_map)
    for v in llm_out.verdicts:
        existing = merged.get(v.claim_id)
        if existing is None:
            merged[v.claim_id] = v
        elif (
            existing.verdict == ClaimVerdictStatus.SUPPORTED
            and v.verdict != ClaimVerdictStatus.SUPPORTED
        ):
            # Preserve non-optional flag from deterministic check
            v.is_optional = existing.is_optional
            merged[v.claim_id] = v

    all_verdicts = list(merged.values())
    rejected = [v for v in all_verdicts if v.verdict != ClaimVerdictStatus.SUPPORTED]
    blocked_reason = None
    critical_failures = [v for v in rejected if not v.is_optional]
    if critical_failures:
        blocked_reason = "; ".join(f"{v.claim_id}: {v.reason}" for v in critical_failures)

    report = FactCheckReport(
        attempt=attempt,
        passed=len(rejected) == 0,
        verdicts=all_verdicts,
        rejected_count=len(rejected),
        blocked_reason=blocked_reason,
    )
    return report, usage
