"""Blind CV Parser Agent (Agent 2) with programmatic quote verification."""

import re

from pydantic import Field

from agents.base import LLMGateway, load_prompt
from config import Settings
from guardrails import sandbox_untrusted_text
from parsing.models import ParsedDocument
from schemas import (
    CandidateProfile,
    FactCategory,
    FactItem,
    FactStatus,
    SourceType,
    StrictModel,
)


class ExtractedCVFact(StrictModel):
    """Single extracted fact returned by the CV Parser LLM before controller assignment."""

    role_id: str | None = None
    category: FactCategory
    raw_value: str = Field(..., min_length=1, max_length=1000)
    normalized_value: str = Field(..., min_length=1, max_length=1000)
    source_locator: str = Field(..., min_length=1, max_length=120)
    verbatim_excerpt: str = Field(..., min_length=1, max_length=1000)


class CVParserOutput(StrictModel):
    """Structured extraction output produced blind to the job description."""

    full_name: str | None = None
    contact_line: str | None = None
    facts: list[ExtractedCVFact] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _quote_exists_in_source(quote: str, plain_source: str) -> bool:
    """Verify programmatically that `quote` exists in source text (or partial overlap)."""
    q_norm = _normalize_ws(quote)
    s_norm = _normalize_ws(plain_source)
    if not q_norm:
        return False
    if q_norm in s_norm:
        return True
    # Allow minor punctuation normalization on comma/pipe boundaries
    q_tokens = [t for t in re.split(r"[^a-z0-9.+#]+", q_norm) if t]
    return bool(q_tokens and all(tok in s_norm for tok in q_tokens))


def run_cv_parser(
    *,
    session_id: str,
    parsed_doc: ParsedDocument,
    gateway: LLMGateway,
    settings: Settings,
) -> tuple[CandidateProfile, dict[str, int]]:
    """Extract atomic provenance-locked FactItems from located CV blocks (JD-blind)."""
    system_prompt = load_prompt("cv_parser_v1.txt")
    user_prompt = (
        "Extract every verifiable fact from the CV blocks below. "
        "Keep exact dates, titles, employers, degrees, certifications, tools, and metrics:\n\n"
        f"{sandbox_untrusted_text('untrusted_cv', parsed_doc.full_text)}"
    )
    parser_model = settings.llm_model_parser or settings.llm_model_writer or settings.llm_model_main
    raw_out, usage = gateway.invoke_structured(
        session_id=session_id,
        agent_name="cv_parser",
        model_name=parser_model,
        temperature=0.0,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=CVParserOutput,
    )

    plain_source = parsed_doc.plain_text
    verified_facts: list[FactItem] = []
    warnings = list(parsed_doc.warnings) + list(raw_out.warnings)

    for idx, item in enumerate(raw_out.facts, start=1):
        if not _quote_exists_in_source(item.verbatim_excerpt, plain_source):
            warnings.append(
                f"Skipped unverified extraction '{item.raw_value}' "
                "(excerpt not found in source CV)."
            )
            continue
        verified_facts.append(
            FactItem(
                fact_id=f"F-{idx:03d}",
                role_id=item.role_id,
                category=item.category,
                raw_value=item.raw_value.strip(),
                normalized_value=item.normalized_value.strip().lower(),
                status=FactStatus.CONFIRMED,
                source_type=SourceType.CV_BLOCK,
                source_locator=item.source_locator.strip(),
                verbatim_excerpt=item.verbatim_excerpt.strip(),
            )
        )

    profile = CandidateProfile(
        full_name=raw_out.full_name,
        contact_line=raw_out.contact_line,
        facts=verified_facts,
        extraction_warnings=warnings,
    )
    return profile, usage
