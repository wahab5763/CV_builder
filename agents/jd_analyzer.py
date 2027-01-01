"""Job Description Analyzer Agent (Agent 1)."""

from agents.base import LLMGateway, load_prompt
from config import Settings
from guardrails import BadInputError, sandbox_untrusted_text
from schemas import JobProfile


def run_jd_analyzer(
    *,
    session_id: str,
    jd_text: str,
    gateway: LLMGateway,
    settings: Settings,
) -> tuple[JobProfile, dict[str, int]]:
    """Analyze a screened job description into a span-backed JobProfile."""
    system_prompt = load_prompt("jd_analyzer_v1.txt")
    user_prompt = (
        "Analyze the following job description and return a structured JobProfile:\n\n"
        f"{sandbox_untrusted_text('untrusted_jd', jd_text)}"
    )
    profile, usage = gateway.invoke_structured(
        session_id=session_id,
        agent_name="jd_analyzer",
        model_name=settings.llm_model_main,
        temperature=0.0,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=JobProfile,
    )
    if not profile.is_valid_jd:
        raise BadInputError(
            profile.rejection_reason or "Provided text is not a valid job description.",
            field="jd_text",
        )
    return profile, usage
