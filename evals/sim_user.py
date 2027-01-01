"""Automated Simulated Candidate agent for reproducible Path A evaluations.

Sees ONLY the current interviewer question and its hidden synthetic fact sheet.
Never fabricates skills outside the fact sheet and never leaks sheet metadata.
"""

from typing import Literal

from pydantic import Field

from agents.base import LLMGateway
from config import Settings
from schemas import AnswerAction, InterviewQuestion, StrictModel

SIM_USER_SYSTEM_PROMPT = """You are simulating a real job candidate in a CV interview.
You may ONLY state facts explicitly listed in your HIDDEN_FACT_SHEET below.
Rules:
1. When you have ANY relevant fact in HIDDEN_FACT_SHEET, set `action="reply"` and answer
   truthfully and concisely (1-3 sentences) using ONLY facts from HIDDEN_FACT_SHEET.
2. If asked about a skill, employer, cert, or metric NOT in HIDDEN_FACT_SHEET, set `action="deny"`
   and explicitly say you do not have it; NEVER invent numbers, employers, or skills.
3. If your sheet notes a vague starting persona, give a brief `action="reply"` on turn 1 and
   reveal specific details when asked a follow-up.
"""


class SimulatedReply(StrictModel):
    """Structured answer emitted by the simulated candidate."""

    action: Literal["reply", "deny"]
    answer: str = Field(..., min_length=1, max_length=1000)

    def as_answer_action(self) -> AnswerAction:
        """Convert literal action to AnswerAction enum."""
        return AnswerAction.DENY if self.action == "deny" else AnswerAction.REPLY


def generate_simulated_candidate_reply(
    *,
    session_id: str,
    question: InterviewQuestion,
    candidate_sheet: dict,
    gateway: LLMGateway,
    settings: Settings,
) -> tuple[SimulatedReply, dict[str, int]]:
    """Produce a grounded synthetic candidate reply from a hidden fact sheet."""
    facts_text = "\n".join(f"- {item}" for item in candidate_sheet.get("facts", []))
    persona = candidate_sheet.get("persona", "")
    user_prompt = (
        f"HIDDEN_FACT_SHEET:\n"
        f"Name: {candidate_sheet.get('full_name')}\n"
        f"Persona guidance: {persona}\n"
        f"Facts:\n{facts_text}\n\n"
        f"INTERVIEWER QUESTION #{question.question_number}:\n"
        f"{question.question_text}\n"
        f"(Why it matters: {question.why_it_matters})"
    )
    return gateway.invoke_structured(
        session_id=session_id,
        agent_name="sim_candidate",
        model_name=(
            "openai/gpt-oss-120b" if settings.llm_provider == "groq" else settings.llm_model_main
        ),
        temperature=0.0,
        system_prompt=SIM_USER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=SimulatedReply,
    )
