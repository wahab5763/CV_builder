"""Day 1 foundation unit and API tests (config, schemas, PII redaction, storage, health)."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from config import Settings
from main import create_app
from schemas import (
    CVBullet,
    FactCategory,
    FactItem,
    FactStatus,
    PathMode,
    SessionState,
    SourceType,
)
from storage.base import ConflictError, NotFoundError
from storage.sqlite_store import SqliteSessionStore
from telemetry.logger import redact_text, sanitize_log_payload


def test_config_rejects_missing_secrets_gracefully(tmp_path: Path) -> None:
    """Settings load from defaults with SecretStr protection and zero hardcoded API keys."""
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        files_storage_dir=tmp_path / "files",
    )
    assert cfg.active_api_key_configured() is False
    assert "dev-only" not in repr(cfg.session_signing_secret)
    assert cfg.cookie_secure is False

    prod_cfg = Settings(_env_file=None, app_env="production")
    assert prod_cfg.cookie_secure is True

    groq_cfg = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_model_main="llama-3.3-70b-versatile",
        groq_api_key="gsk_test_placeholder_key",
    )
    assert groq_cfg.active_api_key_configured() is True
    key, base_url = groq_cfg.active_openai_compatible_config()
    assert key == "gsk_test_placeholder_key"
    assert base_url == "https://api.groq.com/openai/v1"


def test_schemas_enforce_immutability_and_provenance() -> None:
    """Immutable categories auto-lock and CVBullet rejects empty supporting_fact_ids."""
    fact = FactItem(
        fact_id="F-001",
        role_id="R-1",
        category=FactCategory.EMPLOYER,
        raw_value="Acme Corp",
        normalized_value="acme corp",
        source_type=SourceType.CV_BLOCK,
        source_locator="cv:p1:b2",
        verbatim_excerpt="Software Engineer at Acme Corp",
    )
    assert fact.immutable is True
    assert fact.status == FactStatus.CONFIRMED

    with pytest.raises(ValidationError):
        CVBullet(claim_id="C-001", text="Built FastAPI service", supporting_fact_ids=[])


def test_log_redaction_strips_secrets_and_pii() -> None:
    """Telemetry sanitizer masks API keys, emails, phones, and raw CV keys."""
    raw = (
        "Contact jane.doe@example.com or +1-555-234-5678 "
        "key sk-testsecret1234567890 groq gsk_testsecret1234567890"
    )
    scrubbed = redact_text(raw)
    assert "jane.doe@example.com" not in scrubbed
    assert "555-234-5678" not in scrubbed
    assert "sk-testsecret" not in scrubbed
    assert "gsk_testsecret" not in scrubbed

    payload = sanitize_log_payload(
        {"session_id": "s_1", "raw_cv_text": "SECRET CV", "answer": "My email a@b.com"}
    )
    assert payload["session_id"] == "s_1"
    assert payload["raw_cv_text"] == "[MASKED]"
    assert payload["answer"] == "[MASKED]"


def test_sqlite_store_owner_isolation_optimistic_lock_and_delete(tmp_path: Path) -> None:
    """Sessions enforce owner isolation, revision conflict (409), idempotency, and hard delete."""
    store = SqliteSessionStore(db_path=tmp_path / "db.sqlite", files_dir=tmp_path / "files")
    store.init_schema()
    assert store.health_check() is True

    state = SessionState(
        session_id="sess_001",
        owner_token_hash="hash_owner_a",
        path=PathMode.PATH_A,
        expires_at=datetime.now(UTC) + timedelta(hours=24),
    )
    store.create_session(state)

    # Foreign owner must fail with NotFoundError (IDOR prevention)
    with pytest.raises(NotFoundError):
        store.get_session("sess_001", "hash_owner_b")

    # Optimistic locking detects stale revision
    loaded = store.get_session("sess_001", "hash_owner_a")
    loaded.revision = 2
    store.save_session(loaded, expected_revision=1)

    with pytest.raises(ConflictError):
        store.save_session(loaded, expected_revision=1)

    # Idempotency reservation prevents double execution
    assert store.reserve_operation("sess_001", "gen-key-1") is True
    assert store.reserve_operation("sess_001", "gen-key-1") is False

    # Artifact directory cleanup on delete
    sdir = store.session_dir("sess_001")
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "cv.pdf").write_bytes(b"%PDF-1.4")

    store.delete_session("sess_001", "hash_owner_a")
    assert not sdir.exists()
    with pytest.raises(NotFoundError):
        store.get_session("sess_001", "hash_owner_a")


def test_health_endpoints_live_and_ready(tmp_path: Path) -> None:
    """Health probes respond 200 OK with X-Request-ID header and no billable calls."""
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'api.db'}",
        files_storage_dir=tmp_path / "sessions",
    )
    app = create_app(settings_override=cfg)
    with TestClient(app) as client:
        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "ok"
        assert "X-Request-ID" in live.headers

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["storage_backend"] == "sqlite"
