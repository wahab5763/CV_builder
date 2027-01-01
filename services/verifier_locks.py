"""Deterministic Fact-Checker code locks and safe claim pruning.

Supplements the independent LLM Fact-Checker with exact programmatic verification of:
1. Fact ID existence & confirmed status (never denied/missing).
2. Numeric & percentage tokens (every number in a claim must appear in its cited facts).
3. Cross-role attribution (a fact bound to ROLE-1 cannot substantiate a bullet in ROLE-2).
4. Immutable Path B entity preservation (employers, job titles, dates, degrees/certs).
"""

import re

from schemas import (
    CandidateProfile,
    ClaimVerdict,
    ClaimVerdictStatus,
    CVDraft,
    FactCategory,
    FactCheckReport,
    FactItem,
    PathMode,
)

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")


def _norm(val: str) -> str:
    return re.sub(r"\s+", " ", val).strip().lower()


def _extract_numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(text))


def run_deterministic_locks(
    *,
    draft: CVDraft,
    profile: CandidateProfile,
    path: PathMode,
) -> list[ClaimVerdict]:
    """Audit CVDraft programmatically against confirmed FactItems."""
    confirmed = profile.confirmed_facts()
    fact_map: dict[str, FactItem] = {f.fact_id: f for f in confirmed}
    verdicts: list[ClaimVerdict] = []

    def _audit_claim(
        *,
        claim_id: str,
        claim_text: str,
        cited_ids: list[str],
        expected_role_id: str | None = None,
        is_optional: bool = True,
    ) -> ClaimVerdict:
        missing_ids = [fid for fid in cited_ids if fid not in fact_map]
        if not cited_ids or missing_ids:
            return ClaimVerdict(
                claim_id=claim_id,
                claim_text=claim_text,
                cited_fact_ids=cited_ids,
                verdict=ClaimVerdictStatus.UNSUPPORTED,
                reason=f"Cited fact IDs missing or unconfirmed: {missing_ids or 'none'}.",
                is_optional=is_optional,
            )

        cited_facts = [fact_map[fid] for fid in cited_ids]

        # Cross-role attribution check (negative control protection)
        if expected_role_id is not None:
            wrong_role = [
                f.fact_id
                for f in cited_facts
                if f.role_id is not None and f.role_id != expected_role_id
            ]
            if wrong_role:
                return ClaimVerdict(
                    claim_id=claim_id,
                    claim_text=claim_text,
                    cited_fact_ids=cited_ids,
                    verdict=ClaimVerdictStatus.MISATTRIBUTED,
                    reason=(
                        f"Facts {wrong_role} belong to a different role than '{expected_role_id}'."
                    ),
                    is_optional=is_optional,
                )

        # Numeric & percentage lock (every number in claim must exist in cited fact evidence)
        claim_nums = _extract_numbers(claim_text)
        if claim_nums:
            source_nums: set[str] = set()
            for f in cited_facts:
                source_nums |= _extract_numbers(f.raw_value)
                source_nums |= _extract_numbers(f.verbatim_excerpt)
            invented_nums = sorted(claim_nums - source_nums)
            if invented_nums:
                return ClaimVerdict(
                    claim_id=claim_id,
                    claim_text=claim_text,
                    cited_fact_ids=cited_ids,
                    verdict=ClaimVerdictStatus.UNSUPPORTED,
                    reason=f"Numeric values {invented_nums} are not present in cited facts.",
                    is_optional=is_optional,
                )

        return ClaimVerdict(
            claim_id=claim_id,
            claim_text=claim_text,
            cited_fact_ids=cited_ids,
            verdict=ClaimVerdictStatus.SUPPORTED,
            reason="Passed deterministic provenance, role-attribution, and numeric locks.",
            is_optional=is_optional,
        )

    # 1. Summary
    verdicts.append(
        _audit_claim(
            claim_id="SUMMARY",
            claim_text=draft.summary,
            cited_ids=draft.summary_fact_ids,
            is_optional=False,
        )
    )

    # 2. Path B Immutable Entity Checks (employers, titles, dates, degrees/certs)
    if path == PathMode.PATH_B:
        employers = {_norm(f.raw_value) for f in confirmed if f.category == FactCategory.EMPLOYER}
        roles = {_norm(f.raw_value) for f in confirmed if f.category == FactCategory.ROLE}
        dates = {_norm(f.raw_value) for f in confirmed if f.category == FactCategory.DATE}
        degrees = {
            _norm(f.raw_value)
            for f in confirmed
            if f.category in (FactCategory.DEGREE, FactCategory.CERTIFICATION)
        }

        for exp in draft.experiences:
            if employers and _norm(exp.employer) not in employers:
                verdicts.append(
                    ClaimVerdict(
                        claim_id=f"{exp.role_id}-EMP",
                        claim_text=exp.employer,
                        cited_fact_ids=[],
                        verdict=ClaimVerdictStatus.IMMUTABLE_MISMATCH,
                        reason=f"Employer '{exp.employer}' does not match verified Path B source.",
                        is_optional=False,
                    )
                )
            if roles and _norm(exp.title) not in roles:
                verdicts.append(
                    ClaimVerdict(
                        claim_id=f"{exp.role_id}-TITLE",
                        claim_text=exp.title,
                        cited_fact_ids=[],
                        verdict=ClaimVerdictStatus.IMMUTABLE_MISMATCH,
                        reason=f"Job title '{exp.title}' does not match verified Path B source.",
                        is_optional=False,
                    )
                )
            if dates and _norm(exp.date_range) not in dates:
                # Also accept when start/end tokens are exact substrings of a verified date fact
                if not any(_norm(exp.date_range) in d or d in _norm(exp.date_range) for d in dates):
                    verdicts.append(
                        ClaimVerdict(
                            claim_id=f"{exp.role_id}-DATE",
                            claim_text=exp.date_range,
                            cited_fact_ids=[],
                            verdict=ClaimVerdictStatus.IMMUTABLE_MISMATCH,
                            reason=f"Date range '{exp.date_range}' alters verified Path B date.",
                            is_optional=False,
                        )
                    )

        for edu in draft.education:
            if degrees and _norm(edu.degree_or_cert) not in degrees:
                if not any(
                    _norm(edu.degree_or_cert) in d or d in _norm(edu.degree_or_cert)
                    for d in degrees
                ):
                    verdicts.append(
                        ClaimVerdict(
                            claim_id=f"EDU-{edu.institution[:12]}",
                            claim_text=edu.degree_or_cert,
                            cited_fact_ids=edu.supporting_fact_ids,
                            verdict=ClaimVerdictStatus.IMMUTABLE_MISMATCH,
                            reason=f"Degree/cert '{edu.degree_or_cert}' alters Path B source.",
                            is_optional=False,
                        )
                    )

    # 3. Experience bullets
    for exp in draft.experiences:
        for bullet in exp.bullets:
            verdicts.append(
                _audit_claim(
                    claim_id=bullet.claim_id,
                    claim_text=bullet.text,
                    cited_ids=bullet.supporting_fact_ids,
                    expected_role_id=exp.role_id,
                    is_optional=True,
                )
            )

    # 4. Skills
    for group_name, entries in draft.skills_grouped.items():
        for idx, skill in enumerate(entries, start=1):
            verdicts.append(
                _audit_claim(
                    claim_id=f"SKILL-{group_name}-{idx}",
                    claim_text=skill.name,
                    cited_ids=skill.supporting_fact_ids,
                    is_optional=True,
                )
            )

    return verdicts


def prune_optional_rejected_claims(
    draft: CVDraft, report: FactCheckReport
) -> tuple[CVDraft, list[str]]:
    """Deterministically drop rejected optional bullets/skills when writer retries exhaust."""
    rejected_ids = {
        v.claim_id
        for v in report.verdicts
        if v.verdict != ClaimVerdictStatus.SUPPORTED and v.is_optional
    }
    if not rejected_ids:
        return draft, []

    pruned_labels: list[str] = []
    updated = draft.model_copy(deep=True)

    for exp in updated.experiences:
        kept_bullets = []
        for b in exp.bullets:
            if b.claim_id in rejected_ids:
                pruned_labels.append(f"{b.claim_id}: {b.text}")
            else:
                kept_bullets.append(b)
        exp.bullets = kept_bullets

    new_skills: dict[str, list] = {}
    for group_name, entries in updated.skills_grouped.items():
        kept_skills = []
        for idx, skill in enumerate(entries, start=1):
            cid = f"SKILL-{group_name}-{idx}"
            if cid in rejected_ids:
                pruned_labels.append(f"{cid}: {skill.name}")
            else:
                kept_skills.append(skill)
        if kept_skills:
            new_skills[group_name] = kept_skills
    updated.skills_grouped = new_skills

    return updated, pruned_labels
