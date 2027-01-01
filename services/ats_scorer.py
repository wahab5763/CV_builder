"""Deterministic 70/10/10/10 ATS Scoring Policy v1.

Guarantees explainable, reproducible Path B before/after comparisons with zero LLM drift.
Never awards keyword credit for repetition stuffing or inferred unconfirmed skills.
"""

import re

from schemas import ATSBreakdown, ATSReport, CandidateProfile, CVDraft, FitTier, JobProfile


def _term_present(terms: list[str], text_lower: str) -> bool:
    for term in terms:
        cleaned = term.strip().lower()
        if not cleaned:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(cleaned)}(?![a-z0-9])"
        if re.search(pattern, text_lower):
            return True
    return False


def score_ats_document(
    *,
    job_profile: JobProfile,
    text_body: str,
    page_count: int = 1,
    has_contact_block: bool = True,
    has_standard_headings: bool = True,
    is_selectable_text: bool = True,
    is_single_column: bool = True,
    candidate_profile: CandidateProfile | None = None,
) -> ATSReport:
    """Compute explainable 70/10/10/10 ATS score against a JobProfile."""
    text_lower = text_body.lower()
    must_haves = job_profile.must_have_terms()
    denied_terms = (
        {d.lower() for d in candidate_profile.denied_terms()} if candidate_profile else set()
    )

    structure_10 = (5.0 if has_contact_block else 0.0) + (5.0 if has_standard_headings else 0.0)
    if page_count <= 2:
        length_10 = 10.0
    elif page_count == 3:
        length_10 = 5.0
    else:
        length_10 = 0.0
    formatting_10 = (5.0 if is_selectable_text else 0.0) + (5.0 if is_single_column else 0.0)

    # Edge case: JD lacks reliable must-have terms -> score unavailable, show /30 doc checks
    if not must_haves:
        return ATSReport(
            score_available=False,
            total_score=None,
            breakdown=ATSBreakdown(
                keyword_coverage_70=None,
                structure_10=structure_10,
                length_10=length_10,
                formatting_10=formatting_10,
            ),
            fit_tier=FitTier.UNAVAILABLE,
            matched_keywords=[],
            missing_keywords=[],
            warnings=["JD lacks reliable must-have requirements; composite ATS score unavailable."],
            page_count=page_count,
        )

    matched: list[str] = []
    missing: list[str] = []
    for req in must_haves:
        terms = [req.normalized_term, *req.aliases]
        if any(t.lower() in denied_terms for t in terms):
            missing.append(req.normalized_term)
            continue
        if _term_present(terms, text_lower):
            matched.append(req.normalized_term)
        else:
            missing.append(req.normalized_term)

    coverage_ratio = len(matched) / len(must_haves)
    keyword_70 = round(70.0 * coverage_ratio, 2)
    total = round(keyword_70 + structure_10 + length_10 + formatting_10)

    warnings: list[str] = []
    if coverage_ratio >= 0.75:
        fit_tier = FitTier.STRONG
    elif coverage_ratio >= 0.50:
        fit_tier = FitTier.MODERATE
    else:
        fit_tier = FitTier.WEAK
        warnings.append(
            f"Weak match: candidate covers {len(matched)}/{len(must_haves)} must-have requirements."
        )

    if not is_single_column:
        warnings.append("Multi-column layout detected; ATS parsers may scramble reading order.")
    if page_count > 2:
        warnings.append(f"Document spans {page_count} pages; target 1-2 pages for ATS readability.")

    return ATSReport(
        score_available=True,
        total_score=total,
        breakdown=ATSBreakdown(
            keyword_coverage_70=keyword_70,
            structure_10=structure_10,
            length_10=length_10,
            formatting_10=formatting_10,
        ),
        fit_tier=fit_tier,
        matched_keywords=matched,
        missing_keywords=missing,
        warnings=warnings,
        page_count=page_count,
    )


def draft_to_plain_text(draft: CVDraft) -> str:
    """Flatten a verified CVDraft into normalized plain text for ATS keyword evaluation."""
    parts = [draft.header_name, draft.contact_line, "Summary", draft.summary, "Experience"]
    for exp in draft.experiences:
        parts.append(f"{exp.title} | {exp.employer} | {exp.date_range}")
        parts.extend(b.text for b in exp.bullets)
    parts.append("Skills")
    for grp, items in draft.skills_grouped.items():
        parts.append(f"{grp}: " + ", ".join(s.name for s in items))
    parts.append("Education")
    for edu in draft.education:
        parts.append(f"{edu.degree_or_cert} | {edu.institution} | {edu.date_range}")
    return "\n".join(parts)
