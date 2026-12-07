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

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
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

    # --- Gemini ---
    gemini_api_key: SecretStr | None = None
    # Operational generation model. gemini-3.5-flash-lite is the model with recorded successful
    # live runs (2026-12-07). GEMINI_GENERATION_MODEL is accepted as the older name.
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        validation_alias=AliasChoices(
            "gemini_model", "GEMINI_MODEL", "gemini_generation_model", "GEMINI_GENERATION_MODEL"
        ),
    )
    # Evaluated only by scripts.diagnose_gemini and the opt-in live tests. Never serves answers and is
    # never used as a fallback. Unverified until a successful live run is recorded.
    gemini_candidate_model: str | None = "gemini-3.8-flash"
    # Optional second model, tried once only when the primary fails with a transient error after its
    # retries. Off unless set explicitly; diagnostics then report requested vs. used model.
    gemini_fallback_model: str | None = None
    gemini_embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = SCHEMA_EMBEDDING_DIMENSIONS
    # Per HTTP attempt. The SDK forwards it to the server, which rejects deadlines under 10 s (verified).
    gemini_timeout_s: int = Field(default=20, ge=10, le=300)
    # Thinking tokens count against this cap, so it must leave room beyond the visible answer.
    gemini_max_output_tokens: int = Field(default=4096, ge=256, le=65536)
    # SDK retry policy (HttpRetryOptions) for 502/503/504 and transport errors (timeouts, connection
    # errors). Attempts include the first request. Delay = min(max, initial * 2^n) + uniform(0, jitter).
    gemini_max_attempts: int = Field(default=3, ge=1, le=5)
    gemini_retry_initial_delay_s: float = Field(default=1.0, ge=0, le=30)
    gemini_retry_max_delay_s: float = Field(default=8.0, ge=0, le=60)
    gemini_retry_jitter_s: float = Field(default=1.0, ge=0, le=10)
    # 429: retried once, and only if the error carries a RetryInfo delay no longer than this and the
    # exhausted quota is not a daily one. Otherwise the call fails at once with the retry-after time.
    gemini_rate_limit_max_wait_s: float = Field(default=10.0, ge=0, le=60)
    # Confirm the configured model IDs with models.get when the API starts (needs GEMINI_API_KEY).
    gemini_startup_check: bool = True

    # --- Embedding calls (model and dimensions unchanged; these only bound the calls) ---
    # Per HTTP attempt; the server rejects deadlines under 10 s. The SDK adds no retries of its own
    # (verified 2026-12-07): the embedder's loop is the only one.
    gemini_embedding_timeout_s: int = Field(default=30, ge=10, le=300)
    # Attempts include the first. Retried: timeouts, connection errors, 5xx and per-minute 429s.
    # Never retried: daily quota, invalid key, unknown model, malformed request.
    gemini_embedding_max_attempts: int = Field(default=4, ge=1, le=6)
    # Wait before retry n = min(max, initial * 2^(n-1)), or the API's RetryInfo delay if longer.
    gemini_embedding_retry_initial_delay_s: float = Field(default=2.0, ge=0, le=30)
    gemini_embedding_retry_max_delay_s: float = Field(default=8.0, ge=0, le=60)
    # Circuit breaker: after this many consecutive failed embedding calls (each after its retries),
    # refuse calls for EMBEDDING_BREAKER_RESET_S seconds, then allow one trial call.
    embedding_breaker_failure_threshold: int = Field(default=3, ge=1, le=20)
    embedding_breaker_reset_s: float = Field(default=30.0, ge=1, le=600)

    # --- Tutor request ---
    # Total time budget for one answer: embedding + retrieval + generation + one repair. No new HTTP
    # attempt starts unless at least 10 s of it are left. 90 s lets the default generation policy run
    # in full in the worst case (3 x 20 s attempts + 2 x 9 s waits = 78 s); typical answers take 3-8 s.
    tutor_request_deadline_s: float = Field(default=90.0, ge=15, le=600)

    # --- Conversation (M6) ---
    # History given to the rewriter and the tutor: the last N messages of the same session only.
    history_max_messages: int = Field(default=8, ge=0, le=40)
    # Tutor turns older than the latest exchange are shortened to this many characters.
    history_compressed_chars: int = Field(default=300, ge=50, le=1200)
    # Share of the request deadline the query rewrite may use (one attempt; on failure the
    # previous student turn + the new message is used as the retrieval query).
    rewrite_budget_s: float = Field(default=20.0, ge=10, le=60)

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

    @field_validator(
        "gemini_api_key", "database_url", "gemini_candidate_model", "gemini_fallback_model", mode="before"
    )
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("gemini_model", "gemini_embedding_model")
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
