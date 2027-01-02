"""Shared async/sync LLM gateway with bounded retries, timeouts, and token accounting."""

import re
import time
from pathlib import Path
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from config import Settings
from guardrails import UpstreamUnavailableError
from telemetry.logger import get_logger

TModel = TypeVar("TModel", bound=BaseModel)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt(filename: str) -> str:
    """Load a versioned system prompt template from `agents/prompts/`."""
    path = PROMPTS_DIR / filename
    return path.read_text(encoding="utf-8").strip()


def _is_retryable_exc(exc: BaseException) -> bool:
    """Retry transient network/timeout/rate-limit errors, never auth/404/422 errors."""
    status_code = getattr(exc, "status_code", None)
    if status_code is not None and int(status_code) in (400, 401, 403, 404, 422):
        return False
    return True


def _is_schema_400_error(exc: BaseException) -> bool:
    """Detect Groq/OpenAI 400 failed_generation when strict json_schema omits a field."""
    status_code = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    return status_code == 400 and ("json" in msg or "schema" in msg or "failed_generation" in msg)


_RETRY_AFTER_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


def _smart_wait(retry_state: RetryCallState) -> float:
    """Honor provider 'try again in Xs' 429 hint (bounded to 45s), else exponential jitter."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if exc is not None:
        m = _RETRY_AFTER_RE.search(str(exc))
        if m:
            return min(float(m.group(1)) + 1.0, 45.0)
    return float(wait_random_exponential(multiplier=1.0, max=8.0)(retry_state))


class LLMGateway:
    """Centralized LLM invocation wrapper enforcing timeouts, retries, and usage tracking."""

    def __init__(self, settings: Settings, *, client_override: Any | None = None) -> None:
        self._settings = settings
        self._client_override = client_override
        self._logger = get_logger("cv_builder.llm", level=settings.log_level)
        self.usage_by_session: dict[str, dict[str, dict[str, int]]] = {}

    def _build_model(self, model_name: str, temperature: float) -> Any:
        if self._client_override is not None:
            return self._client_override
        api_key, base_url = self._settings.active_openai_compatible_config()
        if not api_key:
            raise UpstreamUnavailableError(
                f"LLM API key for provider '{self._settings.llm_provider}' is not configured."
            )
        extra_kwargs: dict[str, Any] = {}
        if self._settings.llm_provider == "groq" and model_name == "qwen/qwen3.8-27b":
            # qwen/qwen3.8-27b handles json_mode cleanly without strict additionalProperties quirks
            pass
        if "gpt-oss" in model_name.lower():
            extra_kwargs["reasoning_effort"] = self._settings.llm_reasoning_effort
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=self._settings.llm_max_output_tokens,
            timeout=self._settings.llm_timeout_seconds,
            max_retries=0,  # Managed explicitly via tenacity below
            **extra_kwargs,
        )

    def invoke_structured(
        self,
        *,
        session_id: str,
        agent_name: str,
        model_name: str,
        temperature: float,
        system_prompt: str,
        user_prompt: str,
        schema: type[TModel],
    ) -> tuple[TModel, dict[str, int]]:
        """Invoke an LLM with Pydantic structured output, bounded retries, and latency logging.

        Returns `(parsed_model, usage_dict)`.
        """
        started = time.perf_counter()

        def _fallback_models() -> list[str]:
            if self._client_override is not None:
                return [model_name]
            candidates = [model_name]
            for alt in (
                self._settings.llm_model_writer,
                self._settings.llm_model_main,
                self._settings.llm_model_checker,
            ):
                if alt and alt not in candidates:
                    candidates.append(alt)
            return candidates

        last_exc: Exception | None = None
        for active_model in _fallback_models():
            try:
                @retry(
                    stop=stop_after_attempt(self._settings.llm_max_retries + 1),
                    wait=_smart_wait,
                    retry=retry_if_exception(_is_retryable_exc),
                    reraise=True,
                )
                def _attempt_invoke(m_name: str = active_model) -> tuple[TModel, dict[str, int]]:
                    model = self._build_model(m_name, temperature)
                    try:
                        structured = model.with_structured_output(schema, include_raw=True)
                        raw_out = structured.invoke(
                            [
                                SystemMessage(content=system_prompt),
                                HumanMessage(content=user_prompt),
                            ]
                        )
                    except Exception as inner_exc:
                        if not _is_schema_400_error(inner_exc):
                            raise
                        compact_keys = ", ".join(schema.model_fields.keys())
                        schema_hint = (
                            f"{user_prompt}\n\n"
                            f"Return ONLY valid JSON with keys: [{compact_keys}]."
                        )
                        structured_fb = model.with_structured_output(
                            schema, method="json_mode", include_raw=True
                        )
                        raw_out = structured_fb.invoke(
                            [
                                SystemMessage(content=system_prompt),
                                HumanMessage(content=schema_hint),
                            ]
                        )
                    if isinstance(raw_out, dict) and "parsed" in raw_out:
                        parsed = raw_out["parsed"]
                        raw_msg = raw_out.get("raw")
                        usage = getattr(raw_msg, "usage_metadata", None) or {}
                        if parsed is None:
                            parsing_err = raw_out.get("parsing_error")
                            raise ValueError(f"Structured output parsing failed: {parsing_err}")
                        return parsed, {
                            "input_tokens": int(usage.get("input_tokens", 0)),
                            "output_tokens": int(usage.get("output_tokens", 0)),
                            "total_tokens": int(usage.get("total_tokens", 0)),
                        }
                    return raw_out, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

                result, usage = _attempt_invoke()
                latency_ms = int((time.perf_counter() - started) * 1000)
                sess_bucket = self.usage_by_session.setdefault(session_id, {})
                agent_bucket = sess_bucket.setdefault(
                    agent_name,
                    {
                        "calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "latency_ms": 0,
                    },
                )
                agent_bucket["calls"] += 1
                agent_bucket["input_tokens"] += usage.get("input_tokens", 0)
                agent_bucket["output_tokens"] += usage.get("output_tokens", 0)
                agent_bucket["total_tokens"] += usage.get("total_tokens", 0)
                agent_bucket["latency_ms"] += latency_ms
                self._logger.info(
                    "Agent LLM call succeeded",
                    extra={
                        "extra_fields": {
                            "session_id": session_id,
                            "agent_name": agent_name,
                            "model": active_model,
                            "latency_ms": latency_ms,
                            **usage,
                        }
                    },
                )
                return result, usage
            except UpstreamUnavailableError:
                raise
            except Exception as exc:
                last_exc = exc
                self._logger.warning(
                    "Model attempt exhausted; checking fallback",
                    extra={
                        "extra_fields": {
                            "session_id": session_id,
                            "agent_name": agent_name,
                            "model": active_model,
                            "error_type": type(exc).__name__,
                        }
                    },
                )

        latency_ms = int((time.perf_counter() - started) * 1000)
        self._logger.error(
            "Agent LLM call failed",
            extra={
                "extra_fields": {
                    "session_id": session_id,
                    "agent_name": agent_name,
                    "model": model_name,
                    "latency_ms": latency_ms,
                    "error_type": type(last_exc).__name__ if last_exc else "UnknownError",
                }
            },
        )
        raise UpstreamUnavailableError(
            f"Upstream LLM unavailable during {agent_name}. "
            "Your session progress is saved; please retry."
        ) from last_exc
