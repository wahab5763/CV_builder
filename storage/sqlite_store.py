"""SQLite-backed durable SessionRepository for local development and pytest suites.

Uses WAL mode, explicit transactions, optimistic revision checks, and owner-scoped
access isolation matching the production PostgreSQL repository contract.
"""

import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from schemas import SessionState
from storage.base import ConflictError, NotFoundError


class SqliteSessionStore:
    """Thread-safe SQLite session store with filesystem artifact cleanup."""

    def __init__(self, db_path: Path, files_dir: Path) -> None:
        self._db_path = db_path
        self._files_dir = files_dir
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._files_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables for sessions and idempotent operations."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    owner_token_hash TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    state_json TEXT NOT NULL,
                    expires_at TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sessions_expires
                ON sessions (expires_at);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS operation_keys (
                    session_id TEXT NOT NULL,
                    op_key TEXT NOT NULL,
                    response_json TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, op_key),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                """
            )

    def health_check(self) -> bool:
        """Verify SQLite database responds to a lightweight query."""
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1;").fetchone()
            return True
        except sqlite3.Error:
            return False

    def create_session(self, state: SessionState) -> SessionState:
        """Insert a new session state row."""
        now_iso = datetime.now(UTC).isoformat()
        expires_iso = state.expires_at.isoformat() if state.expires_at else None
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, owner_token_hash, revision, state_json, expires_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        state.session_id,
                        state.owner_token_hash,
                        state.revision,
                        state.model_dump_json(),
                        expires_iso,
                        now_iso,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        return state

    def get_session(self, session_id: str, owner_token_hash: str) -> SessionState:
        """Return session only if it exists, is unexpired, and matches owner_token_hash."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT state_json, expires_at FROM sessions
                WHERE session_id = ? AND owner_token_hash = ?;
                """,
                (session_id, owner_token_hash),
            ).fetchone()
        if row is None:
            raise NotFoundError("Session not found.")
        if row["expires_at"]:
            exp = datetime.fromisoformat(row["expires_at"])
            if exp <= datetime.now(UTC):
                self.delete_session(session_id, owner_token_hash)
                raise NotFoundError("Session expired.")
        return SessionState.model_validate_json(row["state_json"])

    def save_session(
        self, state: SessionState, expected_revision: int | None = None
    ) -> SessionState:
        """Update session state atomically with optional optimistic revision lock."""
        state.updated_at = datetime.now(UTC)
        expires_iso = state.expires_at.isoformat() if state.expires_at else None
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                if expected_revision is not None:
                    cur = conn.execute(
                        """
                        UPDATE sessions
                        SET revision = ?, state_json = ?, expires_at = ?, updated_at = ?
                        WHERE session_id = ? AND owner_token_hash = ? AND revision = ?;
                        """,
                        (
                            state.revision,
                            state.model_dump_json(),
                            expires_iso,
                            state.updated_at.isoformat(),
                            state.session_id,
                            state.owner_token_hash,
                            expected_revision,
                        ),
                    )
                    if cur.rowcount == 0:
                        exists = conn.execute(
                            "SELECT revision FROM sessions "
                            "WHERE session_id = ? AND owner_token_hash = ?;",
                            (state.session_id, state.owner_token_hash),
                        ).fetchone()
                        conn.execute("ROLLBACK;")
                        if exists is None:
                            raise NotFoundError("Session not found.")
                        raise ConflictError(
                            f"Stale revision {expected_revision}; current is {exists['revision']}."
                        )
                else:
                    cur = conn.execute(
                        """
                        UPDATE sessions
                        SET revision = ?, state_json = ?, expires_at = ?, updated_at = ?
                        WHERE session_id = ? AND owner_token_hash = ?;
                        """,
                        (
                            state.revision,
                            state.model_dump_json(),
                            expires_iso,
                            state.updated_at.isoformat(),
                            state.session_id,
                            state.owner_token_hash,
                        ),
                    )
                    if cur.rowcount == 0:
                        conn.execute("ROLLBACK;")
                        raise NotFoundError("Session not found.")
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        return state

    def reserve_operation(self, session_id: str, op_key: str) -> bool:
        """Reserve an idempotent operation key; returns False if duplicate."""
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT INTO operation_keys (session_id, op_key, response_json, created_at)
                    VALUES (?, ?, NULL, ?);
                    """,
                    (session_id, op_key, now_iso),
                )
                conn.execute("COMMIT;")
                return True
            except sqlite3.IntegrityError:
                conn.execute("ROLLBACK;")
                return False

    def save_idempotent_response(self, session_id: str, op_key: str, payload_json: str) -> None:
        """Attach serialized output to an already reserved operation key."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE operation_keys SET response_json = ?
                WHERE session_id = ? AND op_key = ?;
                """,
                (payload_json, session_id, op_key),
            )

    def get_idempotent_response(self, session_id: str, op_key: str) -> str | None:
        """Return cached response JSON if a prior idempotent call completed."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM operation_keys WHERE session_id = ? AND op_key = ?;",
                (session_id, op_key),
            ).fetchone()
        return row["response_json"] if row else None

    def session_dir(self, session_id: str) -> Path:
        """Return sandboxed filesystem path for a session's generated artifacts."""
        safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))
        path = (self._files_dir / safe_id).resolve()
        if self._files_dir.resolve() not in path.parents:
            raise ValueError("Invalid session storage path.")
        return path

    def delete_session(self, session_id: str, owner_token_hash: str) -> None:
        """Purge session DB records and all artifact files on disk."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id = ? AND owner_token_hash = ?;",
                (session_id, owner_token_hash),
            )
        if cur.rowcount == 0:
            raise NotFoundError("Session not found.")
        sdir = self.session_dir(session_id)
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)

    def purge_expired_sessions(self) -> int:
        """Delete expired sessions and return number purged."""
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id FROM sessions WHERE expires_at IS NOT NULL AND expires_at <= ?;",
                (now_iso,),
            ).fetchall()
            if not rows:
                return 0
            conn.execute(
                "DELETE FROM sessions WHERE expires_at IS NOT NULL AND expires_at <= ?;",
                (now_iso,),
            )
        for row in rows:
            sdir = self.session_dir(row["session_id"])
            if sdir.exists():
                shutil.rmtree(sdir, ignore_errors=True)
        return len(rows)
