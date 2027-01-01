"""Langfuse tracing adapter with PII masking and safe offline fallback."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from config import Settings
from telemetry.logger import sanitize_log_payload


class TracingClient:
    """Thin wrapper around Langfuse supporting masked metadata-only tracing."""

    def __init__(self, settings: Settings) -> None:
        self._enabled = bool(
            settings.langfuse_enabled
            and settings.langfuse_public_key
            and settings.langfuse_secret_key
        )
        self._client: Any = None
        if self._enabled:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key.get_secret_value(),
                    secret_key=settings.langfuse_secret_key.get_secret_value(),
                    host=settings.langfuse_host,
                )
            except Exception:
                self._enabled = False
                self._client = None

    @property
    def enabled(self) -> bool:
        """Return True when active Langfuse tracing is initialized."""
        return self._enabled and self._client is not None

    @contextmanager
    def span(
        self,
        *,
        session_id: str,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Record a masked trace span without exposing CV contents or secrets."""
        safe_meta = sanitize_log_payload(metadata or {})
        trace_ctx: dict[str, Any] = {"session_id": session_id, "span": name, "metadata": safe_meta}
        if not self.enabled:
            yield trace_ctx
            return

        span_obj = None
        try:
            trace = self._client.trace(id=session_id, name="cv_builder_session", metadata=safe_meta)
            span_obj = trace.span(name=name, metadata=safe_meta)
            yield trace_ctx
        finally:
            if span_obj is not None:
                try:
                    span_obj.end()
                except Exception:
                    pass
