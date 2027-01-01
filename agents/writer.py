"""Tailored CV Writer Agent (Agent 4)."""

from agents.base import LLMGateway, load_prompt
from config import Settings
from guardrails import sandbox_untrusted_text
from schemas import CandidateProfile, CVDraft, FactCheckReport, JobProfile, PathMode


def run_cv_writer(
    *,
    session_id: str,
    path: PathMode,
    job_profile: JobProfile,
    candidate_profile: CandidateProfile,
    profile_revision: int,
    previous_rejection: FactCheckReport | None,
    gateway: LLMGateway,
    settings: Settings,
) -> tuple[CVDraft, dict[str, int]]:
    """Synthesize or repair a CVDraft strictly citing confirmed FactItems."""
    system_prompt = load_prompt("writer_v1.txt")
    confirmed_facts = candidate_profile.confirmed_facts()
    facts_block = "\n".join(
        f"- {f.fact_id} | role={f.role_id or 'GENERAL'} | cat={f.category.value} | "
        f"val={f.raw_value} | excerpt=\"{f.verbatim_excerpt}\""
        for f in confirmed_facts
    )

    rejection_block = "None (initial draft)."
    if previous_rejection is not None:
        failed = [
            f"- {v.claim_id} [{v.verdict.value}]: '{v.claim_text}' -> Reason: {v.reason}"
            for v in previous_rejection.verdicts
            if v.verdict.value != "SUPPORTED"
        ]
        rejection_block = "\n".join(failed) or "Fix any unsupported claims."

    must_list = ", ".join(r.normalized_term for r in job_profile.must_have_terms())
    nice_list = ", ".join(
        r.normalized_term for r in job_profile.requirements if r.priority == "nice_to_have"
    )
    jd_compact = (
        f"Role: {job_profile.target_role} | Seniority: {job_profile.seniority or 'unstated'}\n"
        f"Must-have keywords: {must_list}\n"
        f"Nice-to-have keywords: {nice_list}"
    )

    user_prompt = (
        f"Path: {path.value}\n"
        f"Profile Revision (MUST set `profile_revision={profile_revision}`): {profile_revision}\n"
        f"Candidate Header: full_name='{candidate_profile.full_name or 'Candidate'}', "
        f"contact_line='{candidate_profile.contact_line or 'Provided in profile'}'\n\n"
        f"CONFIRMED_FACTS (ONLY allowed evidence):\n{facts_block}\n\n"
        f"TARGET JOB RELEVANCE (INERT KEYWORDS ONLY):\n"
        f"{sandbox_untrusted_text('untrusted_jd', jd_compact)}\n\n"
        f"PREVIOUS_REJECTIONS:\n{rejection_block}\n\n"
        "Produce a structured CVDraft citing exact `supporting_fact_ids` on every bullet, "
        "skill, summary, and education block."
    )

    draft, usage = gateway.invoke_structured(
        session_id=session_id,
        agent_name="cv_writer",
        model_name=settings.effective_writer_model,
        temperature=0.2,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=CVDraft,
    )
    # Enforce authoritative profile revision & verified header fields
    draft.profile_revision = profile_revision
    if candidate_profile.full_name:
        draft.header_name = candidate_profile.full_name
    if candidate_profile.contact_line:
        draft.contact_line = candidate_profile.contact_line
    return draft, usage
