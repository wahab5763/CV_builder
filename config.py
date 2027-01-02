"""Centralized, environment-driven application configuration.

All operational limits, security settings, LLM parameters, and storage paths live here.
Secrets are loaded strictly from environment variables and wrapped in SecretStr so they
never appear in tracebacks, repr(), or structured logs.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables / `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime
    app_name: str = "AI CV Builder & Optimizer"
    app_version: str = "0.1.0"
    app_env: Literal["development", "staging", "production"] = "development"
    debug: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    port: int = 8000

    # Security & Access Control (G06)
    session_signing_secret: SecretStr = Field(
        default=SecretStr("dev-only-insecure-secret-change-in-production"),
    )
    owner_cookie_name: str = "cvb_owner"
    allowed_origins: str = "http://127.0.0.1:8000,http://localhost:8000"

    # Persistence & Retention (G08)
    database_url: str = "sqlite:///./data/cv_builder.db"
    files_storage_dir: Path = Path("./data/sessions")
    session_ttl_hours: int = 24

    # LLM Configuration
    llm_provider: Literal["openai", "groq", "google", "anthropic"] = "openai"
    llm_model_main: str = "gpt-4o-mini"
    llm_model_parser: str | None = None
    llm_model_writer: str | None = None
    llm_model_checker: str = "gpt-4o-mini"
    llm_model_judge: str = "gpt-4o-mini"
    openai_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    google_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    llm_timeout_seconds: float = 25.0
    llm_max_retries: int = 2
    llm_max_input_tokens: int = 24_000
    llm_max_output_tokens: int = 6_144
    llm_reasoning_effort: Literal["low", "medium", "high"] = "low"

    # Guardrails & Loop Bounds (G01–G04)
    min_jd_chars: int = 50
    max_jd_chars: int = 20_000
    max_answer_chars: int = 2_000
    max_cv_bytes: int = 5 * 1024 * 1024  # 5 MiB
    max_docx_expanded_bytes: int = 25 * 1024 * 1024  # 25 MiB zip-bomb protection
    min_cv_chars_per_page: int = 50  # Scanned PDF detection threshold
    max_path_a_questions: int = 12
    max_path_b_questions: int = 6
    max_writer_attempts: int = 3  # 1 initial + 2 repairs
    max_checker_attempts: int = 4  # 3 draft checks + 1 post-prune final check

    # Rate Limiting
    rate_limit_sessions_per_hour: int = 5
    rate_limit_requests_per_minute: int = 30

    # Rendering
    pdf_render_engine: Literal["auto", "libreoffice", "reportlab"] = "auto"

    # Observability (Langfuse)
    langfuse_enabled: bool = False
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    @field_validator("files_storage_dir", mode="before")
    @classmethod
    def _coerce_path(cls, value: str | Path) -> Path:
        return Path(value)

    @property
    def is_production(self) -> bool:
        """Return True when running in production environment."""
        return self.app_env == "production"

    @property
    def cookie_secure(self) -> bool:
        """Enforce Secure cookies in production/HTTPS while allowing local HTTP dev."""
        return self.is_production

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def is_postgres(self) -> bool:
        """Return True when configured with a PostgreSQL DSN."""
        return self.database_url.startswith(("postgres://", "postgresql://"))

    @property
    def effective_writer_model(self) -> str:
        """Return dedicated writer model if set, else fall back to llm_model_main."""
        return (self.llm_model_writer or self.llm_model_main).strip()

    def active_api_key_configured(self) -> bool:
        """Check whether an API key exists for the selected LLM provider."""
        mapping = {
            "openai": self.openai_api_key,
            "groq": self.groq_api_key,
            "google": self.google_api_key,
            "anthropic": self.anthropic_api_key,
        }
        secret = mapping.get(self.llm_provider)
        return bool(secret and secret.get_secret_value().strip())

    def active_openai_compatible_config(self) -> tuple[str, str | None]:
        """Return (api_key, base_url) for OpenAI or Groq OpenAI-compatible endpoints."""
        if self.llm_provider == "groq":
            key = self.groq_api_key.get_secret_value().strip() if self.groq_api_key else ""
            return key, self.groq_base_url
        if self.llm_provider == "openai":
            key = self.openai_api_key.get_secret_value().strip() if self.openai_api_key else ""
            return key, None
        raise ValueError(f"Provider '{self.llm_provider}' does not use OpenAI-compatible config.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
