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

    # --- Gemini (generation and embeddings, one API key) ---
    gemini_api_key: SecretStr | None = None
    # Primary generation model. Model IDs live only in configuration; the startup check
    # (GET /health/models) confirms them against models.list for this key.
    gemini_model: str = "gemini-3.5-flash-lite"
    # Optional second Gemini model with its own per-model quota and capacity. Used when the primary
    # fails transiently (503, timeout, 429, daily quota) or while the primary's breaker is open.
    # gemini-3.5-flash answered live on 2026-12-08 while gemini-3.5-flash-lite returned 503.
    # Blank disables model fallback.
    gemini_fallback_model: str | None = "gemini-3.5-flash"
    # Per HTTP attempt; cut to what is left of the request deadline.
    gemini_timeout_s: int = Field(default=30, ge=5, le=300)
    # Output cap per answer (thinking tokens count towards it).
    gemini_max_output_tokens: int = Field(default=2048, ge=256, le=65536)
    # Hidden reasoning cap: minimal | low | medium | high, blank = model default (not sent).
    # Answers use GEMINI_THINKING_LEVEL; the query rewrite and concept query use the helper level.
    gemini_thinking_level: Literal["minimal", "low", "medium", "high"] | None = "low"
    gemini_helper_thinking_level: Literal["minimal", "low", "medium", "high"] | None = "minimal"
    # Bounded retries per model for timeouts, connection errors, 5xx and per-minute 429s.
    # Attempts include the first. Delay = min(max, initial * 2^(n-1)) + uniform(0, jitter).
    gemini_max_attempts: int = Field(default=2, ge=1, le=5)
    gemini_retry_initial_delay_s: float = Field(default=1.0, ge=0, le=30)
    gemini_retry_max_delay_s: float = Field(default=4.0, ge=0, le=60)
    gemini_retry_jitter_s: float = Field(default=0.5, ge=0, le=10)
    # 429: waited for max(backoff, retryDelay) only when the delay is at most this; a longer delay
    # ends the call at once and starts a cooldown on that model's client.
    gemini_rate_limit_max_wait_s: float = Field(default=10.0, ge=0, le=60)
    # Client-side pacing per model (sliding 60 s window), so requests queue or are refused locally
    # instead of hitting 429. Set it at or below the key's per-model RPM limit (AI Studio quota
    # page). 0 disables pacing.
    gemini_requests_per_minute: int = Field(default=10, ge=0, le=10000)
    # Per-model circuit breaker in the generation router: after this many consecutive availability
    # or rate-limit failures, the model is skipped (the fallback is tried first) for RESET_S seconds.
    gemini_model_breaker_failure_threshold: int = Field(default=2, ge=1, le=20)
    gemini_model_breaker_reset_s: float = Field(default=120.0, ge=5, le=3600)

    # Embeddings: gemini-embedding-2, 768 dims, text prefixes instead of task_type (see embedder).
    gemini_embedding_model: str = "gemini-embedding-2"
    # Must equal the vector(768) column. Changing it requires a new migration and re-embedding.
    embedding_dimensions: int = SCHEMA_EMBEDDING_DIMENSIONS
    gemini_embedding_timeout_s: int = Field(default=20, ge=5, le=300)
    gemini_embedding_max_attempts: int = Field(default=4, ge=1, le=6)
    gemini_embedding_retry_initial_delay_s: float = Field(default=2.0, ge=0, le=30)
    gemini_embedding_retry_max_delay_s: float = Field(default=8.0, ge=0, le=60)
    # Circuit breaker: after N consecutive failed embedding calls (each after its retries),
    # refuse calls for EMBEDDING_BREAKER_RESET_S seconds, then allow one trial call.
    embedding_breaker_failure_threshold: int = Field(default=3, ge=1, le=20)
    embedding_breaker_reset_s: float = Field(default=30.0, ge=1, le=600)

    # Confirm the configured model IDs at API startup (Gemini models.list, one request).
    provider_startup_check: bool = True

    # --- Tutor request ---
    # Total time budget for one answer: rewrite + embedding + retrieval + generation + one repair.
    # No new HTTP attempt starts unless at least 10 s of it are left, and each attempt's timeout
    # is cut to the time left.
    tutor_request_deadline_s: float = Field(default=90.0, ge=15, le=600)
    # Most Gemini generation requests one turn may send: rewrite or concept query + answer
    # attempts + model fallback + format repair, retries included. Without a cap a turn could send
    # up to 10 (helper on both models 2, answer 2 attempts on each model 4, repair 2 + the other
    # model 2), each one a slot of the per-minute and per-day free-tier quota. 4 covers a helper
    # plus an answer with one retry or fallback (the live M6 demo needed at most 2 per turn); a
    # helper only runs when it leaves at least one request for the answer.
    tutor_max_generation_requests: int = Field(default=4, ge=1, le=20)
    # Challenge mode: hints on one question before BIKI stops adding hints and instead points to the
    # textbook section and asks the smallest step. BIKI never gives the answer away (owner decision,
    # 2026-12-09: "answer dumping should not be done"); it explains why only after a correct attempt.
    challenge_max_hints: int = Field(default=5, ge=1, le=10)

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
        default=0.65,
        ge=-1.0,
        le=1.0,
        description="tau: a chunk must score at least this cosine similarity to become evidence. "
        "0.65 for gemini-embedding-2 (768d), from scripts.validate_retrieval on 2026-12-08 "
        "(retrieval_database_20261208T143413Z.json, 36 probes): midpoint between the off-topic probes "
        "(max 0.612, Ohm's law) and the answerable ones (min 0.691, the bus-inertia probe P28). "
        "Re-derive it after changing the embedding model, the prefixes or the chunking.",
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
    # best cosine and no conversation rewrite formed the query, one small Gemini call names the
    # textbook concepts behind an everyday-language question; that query is searched too. 0.68 sits
    # in the gap between off-topic (max 0.612) and answerable probes (min 0.691) on gemini-embedding-2,
    # so ordinary questions cost no extra call; off-topic ones get the in_scope judgement
    # (out_of_scope vs insufficient_evidence).
    retrieval_expansion: bool = True
    retrieval_expansion_below: float = Field(default=0.68, ge=-1.0, le=1.0)
    # The concept query also runs when the student's own words leave fewer than this many chunks
    # past tau, however well the best one scores (2026-12-08: "How does a seat belt protect
    # passengers?" scored 0.478 on one airbag chunk and nothing else passed, so the inertia /
    # first-law passages never reached the prompt). 0 disables this trigger.
    retrieval_expansion_min_kept: int = Field(default=2, ge=0, le=20)
    # The concept query also runs when no NCERT candidate of the student's own words reaches this
    # cosine, however well supplementary pages score (2026-12-08, m6_chat_demo_20261208T150614Z:
    # for the bus-braking question a NASA page scored 0.691, the best NCERT chunk only 0.664, and
    # the textbook's first-law passage (CH06 s6.4, p. 100) never reached the prompt, so the law was
    # cited to NASA). Same value as RETRIEVAL_EXPANSION_BELOW; -1 disables this trigger.
    retrieval_expansion_primary_below: float = Field(default=0.68, ge=-1.0, le=1.0)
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
        "gemini_api_key",
        "database_url",
        "gemini_fallback_model",
        "gemini_thinking_level",
        "gemini_helper_thinking_level",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("gemini_thinking_level", "gemini_helper_thinking_level", mode="before")
    @classmethod
    def _lower_level(cls, v: object) -> object:
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("gemini_model", "gemini_embedding_model")
    @classmethod
    def _model_id_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("model ID must not be empty")
        return v.strip()

    @model_validator(mode="after")
    def _fallback_model_must_differ(self) -> Settings:
        if self.gemini_fallback_model is not None:
            self.gemini_fallback_model = self.gemini_fallback_model.strip()
            if self.gemini_fallback_model == self.gemini_model:
                raise ValueError("GEMINI_FALLBACK_MODEL must differ from GEMINI_MODEL")
        return self

    @field_validator("embedding_dimensions")
    @classmethod
    def _dimensions_match_schema(cls, v: int) -> int:
        if v != SCHEMA_EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"EMBEDDING_DIMENSIONS={v} does not match the database column "
                f"vector({SCHEMA_EMBEDDING_DIMENSIONS}). Changing it requires a new "
                "migration and re-embedding of all knowledge chunks."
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

    @property
    def generation_models(self) -> list[str]:
        """Primary first, then the fallback when configured."""
        return [self.gemini_model, *([self.gemini_fallback_model] if self.gemini_fallback_model else [])]


@lru_cache
def get_settings() -> Settings:
    return Settings()
