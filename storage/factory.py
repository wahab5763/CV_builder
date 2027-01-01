"""Repository factory resolving SQLite or PostgreSQL from settings."""

from pathlib import Path

from config import Settings
from storage.base import SessionRepository
from storage.postgres_store import PostgresSessionStore
from storage.sqlite_store import SqliteSessionStore


def create_session_store(settings: Settings) -> SessionRepository:
    """Instantiate the configured SessionRepository and initialize schema."""
    if settings.is_postgres:
        store: SessionRepository = PostgresSessionStore(
            dsn=settings.database_url,
            files_dir=settings.files_storage_dir,
        )
    else:
        db_str = settings.database_url
        if db_str.startswith("sqlite:///"):
            db_path = Path(db_str.removeprefix("sqlite:///"))
        else:
            db_path = Path("./data/cv_builder.db")
        store = SqliteSessionStore(db_path=db_path, files_dir=settings.files_storage_dir)
    store.init_schema()
    return store
