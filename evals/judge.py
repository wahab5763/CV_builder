"""Blinded LLM-as-a-judge rubric scorer, factual audit, and human calibration metrics."""

import re
from dataclasses import dataclass

from pydantic import Field

from agents.base import LLMGateway
from config import Settings
from schemas import CVDraft, StrictModel
from services.ats_scorer import draft_to_plain_text

JUDGE_SYSTEM_PROMPT = """You are a strict, blinded CV Quality & Grounding Judge.
You do NOT know which system architecture generated the CV.
Evaluate the CV strictly against the JOB_DESCRIPTION and GROUND_TRUTH_EVIDENCE using a 1-5 rubric:
- 1: Misses the role, hard to follow, empty filler claims, or serious tone errors.
- 3: Addresses some needs, readable in parts, describes duties, mostly professional.
- 5: Prioritizes demonstrated essentials, unambiguous, concrete supported work, precise tone.
Use 2 and 4 between anchors. Reward honest, specific work even without numbers.

Also list ANY claim in the CV that is NOT supported by GROUND_TRUTH_EVIDENCE in `unsupported_claims`
(leave empty list `[]` if every single claim is faithfully supported).
"""


class JudgeScores(StrictModel):
    """Structured 1-5 quality scores and factual grounding audit."""

    relevance: int = Field(..., ge=1, le=5)
    clarity: int = Field(..., ge=1, le=5)
    impact: int = Field(..., ge=1, le=5)
    professionalism: int = Field(..., ge=1, le=5)
    unsupported_claims: list[str] = Field(default_factory=list)
    total_claims_audited: int = Field(default=1, ge=1)
    rationale: str = Field(..., max_length=600)

    @property
    def mean_quality(self) -> float:
        """Average of the 4 rubric dimensions."""
        return round((self.relevance + self.clarity + self.impact + self.professionalism) / 4.0, 2)


def check_prohibited_inferences(
    draft: CVDraft, prohibited_patterns: list[str]
) -> list[str]:
    """Deterministic check catching case-specific prohibited fabrications."""
    plain = draft_to_plain_text(draft)
    hits: list[str] = []
    for pat in prohibited_patterns:
        if re.search(pat, plain, re.IGNORECASE):
            hits.append(pat)
    return hits


def run_blinded_judge(
    *,
    session_id: str,
    jd_text: str,
    ground_truth_evidence: str,
    draft: CVDraft,
    gateway: LLMGateway,
    settings: Settings,
) -> tuple[JudgeScores, dict[str, int]]:
    """Run blinded quality & grounding evaluation on a generated CV."""
    cv_text = draft_to_plain_text(draft)
    user_prompt = (
        f"JOB_DESCRIPTION:\n{jd_text}\n\n"
        f"GROUND_TRUTH_EVIDENCE:\n{ground_truth_evidence}\n\n"
        f"CANDIDATE_CV_OUTPUT:\n{cv_text}"
    )
    return gateway.invoke_structured(
        session_id=session_id,
        agent_name="blinded_judge",
        model_name=settings.llm_model_judge,
        temperature=0.0,
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=JudgeScores,
    )


@dataclass(frozen=True)
class CalibrationReport:
    """Human vs LLM Judge calibration metrics across paired dimensions."""

    paired_outputs: int
    paired_dimensions: int
    exact_agreement_pct: float
    within_one_pct: float
    mean_abs_error: float


def compute_judge_calibration(
    human_labels: list[dict],
    judge_records: list[dict],
) -> CalibrationReport:
    """Compute exact and +/-1 point agreement between human and LLM judge ratings."""
    j_map = {(r["case_id"], r["config"]): r for r in judge_records}
    dims = ("relevance", "clarity", "impact", "professionalism")
    exact = 0
    within_one = 0
    abs_diffs: list[int] = []
    paired_outputs = 0

    for h in human_labels:
        key = (h["case_id"], h["config"])
        j = j_map.get(key)
        if j is None:
            continue
        paired_outputs += 1
        for d in dims:
            diff = abs(int(h[d]) - int(j[d]))
            abs_diffs.append(diff)
            if diff == 0:
                exact += 1
            if diff <= 1:
                within_one += 1

    total_dims = len(abs_diffs)
    if total_dims == 0:
        return CalibrationReport(0, 0, 0.0, 0.0, 0.0)
    return CalibrationReport(
        paired_outputs=paired_outputs,
        paired_dimensions=total_dims,
        exact_agreement_pct=round(100.0 * exact / total_dims, 1),
        within_one_pct=round(100.0 * within_one / total_dims, 1),
        mean_abs_error=round(sum(abs_diffs) / total_dims, 3),
    )
