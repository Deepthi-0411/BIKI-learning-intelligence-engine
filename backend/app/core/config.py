"""Application settings.

Values come from (highest precedence first): real environment variables,
``backend/.env``, then the repository-root ``.env`` (which docker compose also reads).

Secrets are stored as ``SecretStr`` so they never appear in ``repr()``, logs or
tracebacks. Use :meth:`Settings.database_url_for_logs` when a URL must be shown.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url

from app.core.constants import SCHEMA_EMBEDDING_DIMENSIONS

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent

# Later files override earlier ones.
ENV_FILES = (REPO_ROOT / ".env", BACKEND_DIR / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",  # the root .env is shared with docker compose
        case_sensitive=False,
        # Validation errors must not echo inputs: a model-level error would otherwise print
        # the whole input dict, including GEMINI_API_KEY and POSTGRES_PASSWORD.
        hide_input_in_errors=True,
    )

    # --- application ---
    app_name: str = "biki-academic-ai"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # --- database ---
    database_url: SecretStr | None = Field(
        default=None, description="Full SQLAlchemy URL. If unset it is built from POSTGRES_*."
    )
    postgres_host: str = "127.0.0.1"
    postgres_port: int = Field(default=5433, ge=1, le=65535)
    postgres_db: str | None = None
    postgres_user: str | None = None
    postgres_password: SecretStr | None = None
    db_connect_timeout_s: int = Field(default=3, ge=1, le=60)
    db_ready_timeout_seconds: int = Field(
        default=1,
        ge=1,
        le=30,
        description="Deadline for GET /health/ready only (the request pool is unaffected). "
        "Enforced in the app; the probe's own connect_timeout uses the same value but "
        "libpq clamps that to >= 2 s, so an abandoned attempt ends in the background.",
    )

    # --- Gemini (configured now, used from Milestone 4/5) ---
    gemini_api_key: SecretStr | None = None
    gemini_generation_model: str = "gemini-3.8-flash"
    gemini_embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = SCHEMA_EMBEDDING_DIMENSIONS
    # The SDK forwards the timeout to the server, which rejects deadlines under 10 s (verified 2026-12-07).
    gemini_timeout_s: int = Field(default=30, ge=10, le=300)
    # Thinking tokens count against this cap, so it must leave room beyond the visible answer.
    gemini_max_output_tokens: int = Field(default=4096, ge=256, le=65536)
    # Retries of a generation call after a transient 429/5xx. The SDK's own retries are disabled.
    gemini_max_retries: int = Field(default=1, ge=0, le=3)
    # Confirm the configured model IDs with models.get when the API starts (needs GEMINI_API_KEY).
    gemini_startup_check: bool = True

    # --- Retrieval (values from scripts.validate_retrieval, 2026-12-07; see docs/RETRIEVAL_EVALUATION.md) ---
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    retrieval_min_score: float = Field(
        default=0.67,
        ge=-1.0,
        le=1.0,
        description="tau: if the best chunk's cosine similarity is below this, the corpus has no "
        "evidence for the question. Midpoint between off-topic (max 0.612) and answerable "
        "(min 0.730) probes. Re-derive it after changing the embedding model or chunking.",
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, v: object) -> object:
        return v.upper() if isinstance(v, str) else v

    @field_validator("gemini_api_key", "database_url", mode="before")
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("gemini_generation_model", "gemini_embedding_model")
    @classmethod
    def _model_id_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("model ID must not be empty")
        return v.strip()

    @field_validator("embedding_dimensions")
    @classmethod
    def _dimensions_match_schema(cls, v: int) -> int:
        if v != SCHEMA_EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"EMBEDDING_DIMENSIONS={v} does not match the database column "
                f"vector({SCHEMA_EMBEDDING_DIMENSIONS}). Changing it requires a new "
                "migration and re-ingestion of all knowledge chunks."
            )
        return v

    @model_validator(mode="after")
    def _require_database_config(self) -> Settings:
        if self.database_url is None:
            missing = [
                name
                for name, value in (
                    ("POSTGRES_DB", self.postgres_db),
                    ("POSTGRES_USER", self.postgres_user),
                    ("POSTGRES_PASSWORD", self.postgres_password),
                )
                if not value
            ]
            if missing:
                raise ValueError(
                    "Database is not configured: set DATABASE_URL, or set "
                    + ", ".join(missing)
                    + " (see .env.example and backend/.env.example)."
                )
        return self

    # --- derived values ---
    @property
    def sqlalchemy_url(self) -> URL:
        """URL object including the password. Never log this; use database_url_for_logs()."""
        if self.database_url is not None:
            url = make_url(self.database_url.get_secret_value())
            if url.drivername in ("postgresql", "postgres"):
                url = url.set(drivername="postgresql+psycopg")
            return url
        assert self.postgres_password is not None  # guaranteed by validator
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )

    def database_url_for_logs(self) -> str:
        return self.sqlalchemy_url.render_as_string(hide_password=True)

    @property
    def gemini_key_configured(self) -> bool:
        return self.gemini_api_key is not None


@lru_cache
def get_settings() -> Settings:
    return Settings()
