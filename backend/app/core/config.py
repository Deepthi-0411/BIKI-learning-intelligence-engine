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
        # the whole input dict, including GROQ_API_KEY, COHERE_API_KEY and POSTGRES_PASSWORD.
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

    # --- Generation providers ---
    groq_api_key: SecretStr | None = None
    # openai/gpt-oss-120b: listed as a production model in Groq's catalogue (checked 2026-12-07)
    # and supports strict json_schema output. Model IDs live only in configuration.
    groq_generation_model: str = "openai/gpt-oss-120b"
    # Per HTTP attempt; cut to what is left of the request deadline.
    groq_timeout_s: int = Field(default=30, ge=5, le=300)
    # Conservative ceiling for a Class 9 tutoring response; raise only if diagnostics show
    # legitimate truncation. Smaller caps reduce worst-case token use on limited tiers.
    groq_max_completion_tokens: int = Field(default=2048, ge=256, le=65536)
    # Low is sufficient for routine tutoring and avoids spending the limited budget on long
    # internal reasoning. Can be raised for evaluation if answer quality requires it.
    groq_reasoning_effort: Literal["low", "medium", "high"] | None = "low"
    # Unset: the API default is used.
    groq_temperature: float | None = Field(default=None, ge=0, le=2)
    # Bounded retries for timeouts, connection errors, 5xx, 498 (capacity) and 429.
    # Attempts include the first request. Delay = min(max, initial * 2^(n-1)) + uniform(0, jitter).
    groq_max_attempts: int = Field(default=3, ge=1, le=5)
    groq_retry_initial_delay_s: float = Field(default=1.0, ge=0, le=30)
    groq_retry_max_delay_s: float = Field(default=8.0, ge=0, le=60)
    groq_retry_jitter_s: float = Field(default=1.0, ge=0, le=10)
    # 429: waited for max(backoff, retry-after) only when retry-after is at most this; a longer
    # retry-after ends the call at once with the time to wait and starts a cooldown on the client:
    # later calls wait for its end only if that is at most this long, else fail without a request.
    groq_rate_limit_max_wait_s: float = Field(default=10.0, ge=0, le=60)

    # OpenAI uses the same structured Chat Completions contract and shared httpx retry layer.
    openai_api_key: SecretStr | None = None
    openai_enabled: bool = True
    openai_generation_model: str = "gpt-6-luna"
    openai_timeout_s: int = Field(default=30, ge=5, le=300)
    openai_max_completion_tokens: int = Field(default=2048, ge=256, le=128000)
    openai_reasoning_effort: Literal["none", "low", "medium", "high"] | None = "low"
    openai_max_attempts: int = Field(default=2, ge=1, le=5)
    openai_retry_initial_delay_s: float = Field(default=1.0, ge=0, le=30)
    openai_retry_max_delay_s: float = Field(default=4.0, ge=0, le=60)
    openai_retry_jitter_s: float = Field(default=0.5, ge=0, le=10)
    openai_rate_limit_max_wait_s: float = Field(default=10.0, ge=0, le=60)

    # Gemini uses Google's official google-genai SDK. The SDK retry loop is disabled so the
    # bounded retry policy below remains the only retry layer.
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_s: int = Field(default=30, ge=5, le=300)
    gemini_max_output_tokens: int = Field(default=2048, ge=256, le=65536)
    gemini_max_attempts: int = Field(default=2, ge=1, le=5)
    gemini_retry_initial_delay_s: float = Field(default=1.0, ge=0, le=30)
    gemini_retry_max_delay_s: float = Field(default=4.0, ge=0, le=60)
    gemini_retry_jitter_s: float = Field(default=0.5, ge=0, le=10)
    gemini_rate_limit_max_wait_s: float = Field(default=10.0, ge=0, le=60)

    # LLM_PROVIDER is the current primary-provider setting. The older
    # GENERATION_PRIMARY_PROVIDER remains supported for existing local configurations.
    llm_provider: Literal["gemini", "groq", "openai"] | None = None
    generation_primary_provider: Literal["gemini", "groq", "openai"] = "groq"
    generation_fallback_provider: Literal["gemini", "groq", "openai"] | None = "openai"

    # --- Embeddings: Cohere ---
    cohere_api_key: SecretStr | None = None
    # embed-v5.0-fast: in Cohere's model list, supports output_dimension 768 (checked 2026-12-07).
    cohere_embedding_model: str = "embed-v5.0-fast"
    # Must equal the vector(768) column; Cohere returns exactly this many dimensions.
    cohere_embedding_dimensions: int = SCHEMA_EMBEDDING_DIMENSIONS
    cohere_timeout_s: int = Field(default=30, ge=5, le=300)
    # Attempts include the first. Retried: timeouts, connection errors, 5xx and 429 (Cohere
    # documents no retry-after header, so the backoff applies). Never retried: invalid key,
    # unknown model, malformed request.
    cohere_max_attempts: int = Field(default=4, ge=1, le=6)
    cohere_retry_initial_delay_s: float = Field(default=2.0, ge=0, le=30)
    cohere_retry_max_delay_s: float = Field(default=8.0, ge=0, le=60)
    cohere_rate_limit_max_wait_s: float = Field(default=10.0, ge=0, le=60)
    # Circuit breaker: after this many consecutive failed embedding calls (each after its retries),
    # refuse calls for EMBEDDING_BREAKER_RESET_S seconds, then allow one trial call.
    embedding_breaker_failure_threshold: int = Field(default=3, ge=1, le=20)
    embedding_breaker_reset_s: float = Field(default=30.0, ge=1, le=600)

    # Confirm the configured model IDs at API startup (Groq GET /models, Cohere GET /v1/models/{id}).
    provider_startup_check: bool = True

    # --- Tutor request ---
    # Total time budget for one answer: rewrite + embedding + retrieval + generation + one repair.
    # No new HTTP attempt starts unless at least 10 s of it are left, and each attempt's timeout
    # is cut to the time left.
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
        default=0.30,
        ge=-1.0,
        le=1.0,
        description="tau: a chunk must score at least this cosine similarity to become evidence. "
        "0.30 for embed-v5.0-fast (768d), from scripts.validate_retrieval on 2026-12-07 "
        "(retrieval_database_20261207T190233Z.json): no answerable probe refused (lowest top score "
        "0.307), one off-topic probe admitted (Ohm's law, 0.308). The two groups are not separable "
        "with this model. Re-derive it after changing the embedding model or chunking.",
    )

    # Hybrid retrieval: each query variant is searched by cosine similarity and by PostgreSQL
    # full-text search (to_tsvector('english', ...), computed per query: no schema change); the two
    # ranked lists are fused by weighted reciprocal rank (score = sum of weight / (k + rank)).
    # The tau gate above still decides what becomes evidence. Weights from
    # scripts.validate_retrieval (docs/RETRIEVAL_EVALUATION.md, "Hybrid retrieval").
    retrieval_hybrid: bool = True
    retrieval_candidates: int = Field(
        default=20, ge=5, le=100, description="Chunks taken from each ranked list before fusion"
    )
    retrieval_rrf_k: int = Field(default=60, ge=1, le=200, description="Reciprocal rank fusion constant k")
    retrieval_vector_weight: float = Field(default=1.0, ge=0, le=5)
    retrieval_fts_weight: float = Field(default=0.3, ge=0, le=5)
    # Concept query (app.services.query_expander): when the student's own words score below this
    # best cosine and no conversation rewrite formed the query, one small Groq call names the
    # textbook concepts behind an everyday-language question; that query is searched too.
    retrieval_expansion: bool = True
    retrieval_expansion_below: float = Field(default=0.45, ge=-1.0, le=1.0)
    # The concept query also runs when the student's own words leave fewer than this many chunks
    # past tau, however well the best one scores (2026-12-08: "How does a seat belt protect
    # passengers?" scored 0.478 on one airbag chunk and nothing else passed, so the inertia /
    # first-law passages never reached the prompt). 0 disables this trigger.
    retrieval_expansion_min_kept: int = Field(default=2, ge=0, le=20)
    # At least this many NCERT chunks in the evidence when that many passed tau (see
    # app.retrieval.retriever.ensure_primary). 0 keeps the plain interleaved ranking.
    retrieval_min_primary: int = Field(default=2, ge=0, le=20)
    # With no chunk past tau the model can only refuse, so by default no generation request is sent
    # and the server refuses (out_of_scope when the concept query judged it so). True restores the
    # older behaviour of asking the model anyway.
    generate_without_evidence: bool = False

    # --- Level 2: answer evaluation (app.services.answer_evaluator) ---
    # Evidence for an evaluation: top-k chunks past tau for the question + the student's answer.
    evaluation_top_k: int = Field(default=4, ge=1, le=10)
    evaluation_deadline_s: float = Field(default=45.0, ge=10, le=300)

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, v: object) -> object:
        return v.upper() if isinstance(v, str) else v

    @field_validator(
        "groq_api_key",
        "openai_api_key",
        "gemini_api_key",
        "cohere_api_key",
        "database_url",
        "groq_reasoning_effort",
        "openai_reasoning_effort",
        "llm_provider",
        "generation_fallback_provider",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator(
        "groq_generation_model", "openai_generation_model", "gemini_model", "cohere_embedding_model"
    )
    @classmethod
    def _model_id_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("model ID must not be empty")
        return v.strip()

    @model_validator(mode="after")
    def _fallback_provider_must_differ(self) -> Settings:
        primary = self.llm_provider or self.generation_primary_provider
        if self.generation_fallback_provider == primary:
            raise ValueError("GENERATION_FALLBACK_PROVIDER must differ from the primary LLM provider")
        return self

    @field_validator("cohere_embedding_dimensions")
    @classmethod
    def _dimensions_match_schema(cls, v: int) -> int:
        if v != SCHEMA_EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"COHERE_EMBEDDING_DIMENSIONS={v} does not match the database column "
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
    def groq_key_configured(self) -> bool:
        return self.groq_api_key is not None

    @property
    def openai_key_configured(self) -> bool:
        return self.openai_enabled and self.openai_api_key is not None

    @property
    def gemini_key_configured(self) -> bool:
        return self.gemini_api_key is not None

    @property
    def primary_generation_provider(self) -> str:
        return self.llm_provider or self.generation_primary_provider

    @property
    def generation_provider_configured(self) -> bool:
        return self.groq_api_key is not None or self.openai_key_configured or self.gemini_key_configured

    def generation_model_for(self, provider: str) -> str:
        return {
            "gemini": self.gemini_model,
            "openai": self.openai_generation_model,
            "groq": self.groq_generation_model,
        }.get(provider, self.groq_generation_model)

    @property
    def cohere_key_configured(self) -> bool:
        return self.cohere_api_key is not None


@lru_cache
def get_settings() -> Settings:
    return Settings()
