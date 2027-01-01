"""Deterministic Gap Engine comparing JobProfile against CandidateProfile (Path B)."""

import re

from schemas import (
    CandidateProfile,
    FactCategory,
    GapClassification,
    GapEntry,
    GapReport,
    JobProfile,
)

# Common safe domain adjacencies indicating transferable/plausible gaps without inferring ownership
_ADJACENCY_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"docker", "podman", "container", "containers", "kubernetes", "k8s"}),
    frozenset({"postgresql", "postgres", "mysql", "sqlite", "sql", "relational database"}),
    frozenset({"fastapi", "flask", "django", "starlette", "rest api", "restful"}),
    frozenset({"aws", "gcp", "azure", "cloud", "lambda", "ec2", "s3"}),
    frozenset({"pytest", "unittest", "integration test", "unit test", "testing"}),
    frozenset({"git", "github", "gitlab", "ci/cd", "github actions"}),
)


def _tokenize(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9+#.]+", text.lower()) if len(t) >= 2}


def _term_matches_text(term: str, haystack: str) -> bool:
    """Word-boundary match avoiding false substring hits (e.g., 'go' inside 'good')."""
    escaped = re.escape(term.lower().strip())
    if not escaped:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", haystack.lower()))


def compute_gap_report(
    job_profile: JobProfile,
    candidate_profile: CandidateProfile,
    reading_order_warnings: list[str] | None = None,
) -> GapReport:
    """Classify every job requirement against confirmed candidate evidence."""
    confirmed = candidate_profile.confirmed_facts()
    denied_set = {d.lower() for d in candidate_profile.denied_terms()}
    entries: list[GapEntry] = []

    fact_blobs = [
        (f.fact_id, f"{f.raw_value} {f.normalized_value} {f.verbatim_excerpt}".lower(), f)
        for f in confirmed
    ]
    all_candidate_tokens = set()
    for _, blob, _ in fact_blobs:
        all_candidate_tokens |= _tokenize(blob)

    for req in job_profile.requirements:
        search_terms = [req.normalized_term, *req.aliases]
        matched_ids: list[str] = []

        # If explicitly denied earlier, classify as missing_no_signal (never re-ask)
        if any(t.lower() in denied_set for t in search_terms):
            entries.append(
                GapEntry(
                    req_id=req.req_id,
                    requirement_text=req.text,
                    priority=req.priority,
                    classification=GapClassification.MISSING_NO_SIGNAL,
                    supporting_fact_ids=[],
                    rationale="Candidate explicitly indicated they do not have this experience.",
                )
            )
            continue

        for fid, blob, _ in fact_blobs:
            if any(_term_matches_text(term, blob) for term in search_terms):
                matched_ids.append(fid)

        if matched_ids:
            entries.append(
                GapEntry(
                    req_id=req.req_id,
                    requirement_text=req.text,
                    priority=req.priority,
                    classification=GapClassification.DIRECT_MATCH,
                    supporting_fact_ids=matched_ids,
                    rationale="Directly evidenced in candidate profile.",
                )
            )
            continue

        # Check adjacency for transferable signal vs plausible unmentioned gap
        req_tokens = _tokenize(" ".join(search_terms))
        adjacent_ids: list[str] = []
        for group in _ADJACENCY_GROUPS:
            if req_tokens & group and all_candidate_tokens & group:
                for fid, blob, _ in fact_blobs:
                    if _tokenize(blob) & group:
                        adjacent_ids.append(fid)

        if adjacent_ids:
            entries.append(
                GapEntry(
                    req_id=req.req_id,
                    requirement_text=req.text,
                    priority=req.priority,
                    classification=GapClassification.TRANSFERABLE_ONLY,
                    supporting_fact_ids=adjacent_ids,
                    rationale=(
                        "Adjacent experience found; confirm direct tool/skill usage if applicable."
                    ),
                )
            )
            continue

        # Check if candidate has related domain roles/projects where skill might simply be omitted
        has_work_or_project = any(
            f.category in (FactCategory.ROLE, FactCategory.PROJECT, FactCategory.ACHIEVEMENT)
            for f in confirmed
        )
        if req.priority == "must_have" and has_work_or_project:
            entries.append(
                GapEntry(
                    req_id=req.req_id,
                    requirement_text=req.text,
                    priority=req.priority,
                    classification=GapClassification.MISSING_PLAUSIBLE,
                    supporting_fact_ids=[],
                    rationale="Missing from CV; plausible candidate used it in listed roles.",
                )
            )
        else:
            entries.append(
                GapEntry(
                    req_id=req.req_id,
                    requirement_text=req.text,
                    priority=req.priority,
                    classification=GapClassification.MISSING_NO_SIGNAL,
                    supporting_fact_ids=[],
                    rationale="No supporting or adjacent evidence found.",
                )
            )

    return GapReport(
        entries=entries,
        reading_order_warnings=list(reading_order_warnings or []),
    )
