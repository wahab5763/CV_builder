"""PostgreSQL-backed SessionRepository for multi-worker production deployment."""

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from schemas import SessionState
from storage.base import ConflictError, NotFoundError


class PostgresSessionStore:
    """Durable PostgreSQL session repository with owner isolation and optimistic locking."""

    def __init__(self, dsn: str, files_dir: Path) -> None:
        self._dsn = dsn
        self._files_dir = files_dir
        self._files_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self._dsn, row_factory=dict_row, connect_timeout=5) as conn:
            yield conn

    def init_schema(self) -> None:
        """Create tables and indexes idempotently."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        owner_token_hash TEXT NOT NULL,
                        revision INTEGER NOT NULL,
                        state_json TEXT NOT NULL,
                        expires_at TIMESTAMPTZ,
                        updated_at TIMESTAMPTZ NOT NULL
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_sessions_expires
                    ON sessions (expires_at);
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS operation_keys (
                        session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                        op_key TEXT NOT NULL,
                        response_json TEXT,
                        created_at TIMESTAMPTZ NOT NULL,
                        PRIMARY KEY (session_id, op_key)
                    );
                    """
                )
            conn.commit()

    def health_check(self) -> bool:
        """Verify PostgreSQL connectivity without billable calls."""
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    cur.fetchone()
            return True
        except Exception:
            return False

    def create_session(self, state: SessionState) -> SessionState:
        """Insert a new session row."""
        now = datetime.now(UTC)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO sessions (
                        session_id, owner_token_hash, revision, state_json, expires_at, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s);
                    """,
                    (
                        state.session_id,
                        state.owner_token_hash,
                        state.revision,
                        state.model_dump_json(),
                        state.expires_at,
                        now,
                    ),
                )
            conn.commit()
        return state

    def get_session(self, session_id: str, owner_token_hash: str) -> SessionState:
        """Fetch session strictly scoped by owner_token_hash and expiry."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT state_json, expires_at FROM sessions
                    WHERE session_id = %s AND owner_token_hash = %s;
                    """,
                    (session_id, owner_token_hash),
                )
                row = cur.fetchone()
        if row is None:
            raise NotFoundError("Session not found.")
        if row["expires_at"] and row["expires_at"] <= datetime.now(UTC):
            self.delete_session(session_id, owner_token_hash)
            raise NotFoundError("Session expired.")
        return SessionState.model_validate_json(row["state_json"])

    def save_session(
        self, state: SessionState, expected_revision: int | None = None
    ) -> SessionState:
        """Persist updated session state with optional optimistic revision check."""
        state.updated_at = datetime.now(UTC)
        with self._connect() as conn:
            with conn.cursor() as cur:
                if expected_revision is not None:
                    cur.execute(
                        """
                        UPDATE sessions
                        SET revision = %s, state_json = %s, expires_at = %s, updated_at = %s
                        WHERE session_id = %s AND owner_token_hash = %s AND revision = %s;
                        """,
                        (
                            state.revision,
                            state.model_dump_json(),
                            state.expires_at,
                            state.updated_at,
                            state.session_id,
                            state.owner_token_hash,
                            expected_revision,
                        ),
                    )
                    if cur.rowcount == 0:
                        cur.execute(
                            "SELECT revision FROM sessions "
                            "WHERE session_id = %s AND owner_token_hash = %s;",
                            (state.session_id, state.owner_token_hash),
                        )
                        exists = cur.fetchone()
                        conn.rollback()
                        if exists is None:
                            raise NotFoundError("Session not found.")
                        raise ConflictError(
                            f"Stale revision {expected_revision}; current is {exists['revision']}."
                        )
                else:
                    cur.execute(
                        """
                        UPDATE sessions
                        SET revision = %s, state_json = %s, expires_at = %s, updated_at = %s
                        WHERE session_id = %s AND owner_token_hash = %s;
                        """,
                        (
                            state.revision,
                            state.model_dump_json(),
                            state.expires_at,
                            state.updated_at,
                            state.session_id,
                            state.owner_token_hash,
                        ),
                    )
                    if cur.rowcount == 0:
                        conn.rollback()
                        raise NotFoundError("Session not found.")
            conn.commit()
        return state

    def reserve_operation(self, session_id: str, op_key: str) -> bool:
        """Atomically reserve an idempotency key."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO operation_keys (session_id, op_key, response_json, created_at)
                    VALUES (%s, %s, NULL, %s)
                    ON CONFLICT (session_id, op_key) DO NOTHING;
                    """,
                    (session_id, op_key, datetime.now(UTC)),
                )
                inserted = cur.rowcount == 1
            conn.commit()
        return inserted

    def save_idempotent_response(self, session_id: str, op_key: str, payload_json: str) -> None:
        """Persist cached JSON response for an idempotent operation."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE operation_keys SET response_json = %s
                    WHERE session_id = %s AND op_key = %s;
                    """,
                    (payload_json, session_id, op_key),
                )
            conn.commit()

    def get_idempotent_response(self, session_id: str, op_key: str) -> str | None:
        """Retrieve cached idempotent response JSON."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT response_json FROM operation_keys "
                    "WHERE session_id = %s AND op_key = %s;",
                    (session_id, op_key),
                )
                row = cur.fetchone()
        return row["response_json"] if row else None

    def session_dir(self, session_id: str) -> Path:
        """Return sandboxed directory for session artifacts."""
        safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))
        path = (self._files_dir / safe_id).resolve()
        if self._files_dir.resolve() not in path.parents:
            raise ValueError("Invalid session storage path.")
        return path

    def delete_session(self, session_id: str, owner_token_hash: str) -> None:
        """Purge DB session rows and disk artifacts."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM sessions WHERE session_id = %s AND owner_token_hash = %s;",
                    (session_id, owner_token_hash),
                )
                deleted = cur.rowcount
            conn.commit()
        if deleted == 0:
            raise NotFoundError("Session not found.")
        sdir = self.session_dir(session_id)
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)

    def purge_expired_sessions(self) -> int:
        """Remove all expired sessions and clean up disk directories."""
        now = datetime.now(UTC)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM sessions WHERE expires_at IS NOT NULL "
                    "AND expires_at <= %s RETURNING session_id;",
                    (now,),
                )
                rows = cur.fetchall()
            conn.commit()
        for row in rows:
            sdir = self.session_dir(row["session_id"])
            if sdir.exists():
                shutil.rmtree(sdir, ignore_errors=True)
        return len(rows)
