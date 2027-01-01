"""Abstract repository interface for session persistence, locking, and cleanup."""

from typing import Protocol

from schemas import SessionState


class ConflictError(Exception):
    """Raised on optimistic concurrency or invalid state transitions (HTTP 409)."""


class NotFoundError(Exception):
    """Raised when a session or artifact does not exist or fails owner check (HTTP 404)."""


class SessionRepository(Protocol):
    """Storage contract supporting both local SQLite (dev/tests) and PostgreSQL (prod)."""

    def init_schema(self) -> None:
        """Create required tables and indexes idempotently."""
        ...

    def health_check(self) -> bool:
        """Verify database connectivity without LLM calls."""
        ...

    def create_session(self, state: SessionState) -> SessionState:
        """Persist a newly created session state."""
        ...

    def get_session(self, session_id: str, owner_token_hash: str) -> SessionState:
        """Fetch session strictly scoped to its owner token hash."""
        ...

    def save_session(
        self, state: SessionState, expected_revision: int | None = None
    ) -> SessionState:
        """Persist updated session state with optional optimistic revision check."""
        ...

    def reserve_operation(self, session_id: str, op_key: str) -> bool:
        """Atomically reserve an idempotency/turn key; returns False if already processed."""
        ...

    def save_idempotent_response(self, session_id: str, op_key: str, payload_json: str) -> None:
        """Store completed idempotent response payload for safe replay."""
        ...

    def get_idempotent_response(self, session_id: str, op_key: str) -> str | None:
        """Fetch previously stored idempotent response JSON if present."""
        ...

    def delete_session(self, session_id: str, owner_token_hash: str) -> None:
        """Hard-delete session rows, idempotency keys, and artifact files."""
        ...

    def purge_expired_sessions(self) -> int:
        """Delete all expired sessions (G08 TTL enforcement) and return count removed."""
        ...
