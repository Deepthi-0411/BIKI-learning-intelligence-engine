"""Cohere embeddings for documents and queries (one model and dimension for both).

Endpoint: ``POST https://api.cohere.com/v2/embed`` (docs.cohere.com, read 2026-12-07):

* ``embed-v5.0-fast`` supports ``output_dimension`` 256, 512, 768, 1024, 1536 or 2048 (default
  2048). 768 is used so the vectors fit the existing ``vector(768)`` column and HNSW index.
* Asymmetric retrieval uses ``input_type``: stored chunks are embedded with
  ``search_document``, student questions with ``search_query``. Both use the same model and
  dimension, so they share one embedding space.
* At most 96 texts per request. ``embedding_types=["float"]`` is sent explicitly; vectors come
  back in ``embeddings.float`` in input order. ``truncate="NONE"`` makes an over-long input an
  error instead of silently dropping text.
* Whether the vectors are unit length is not documented, so they are L2-normalised here and
  cosine similarity equals the dot product.

Document text keeps the pre-migration preprocessing: ``"title: {title} | text: {chunk}"`` (the
chunk text itself is never changed). Queries are sent as written; the instruction-style prefix
the previous Gemini model needed is replaced by ``input_type``.

Reliability (one logical call = one batch) through ``provider_http``: ``COHERE_MAX_ATTEMPTS``
attempts with exponential backoff for timeouts, connection errors, 5xx and 429; an invalid key
(401, 498), an unknown model (404) or a malformed request (400, 422) fails at once. Each
attempt's timeout is cut to an optional request :class:`Deadline`. A :class:`CircuitBreaker`
refuses calls without any HTTP request after repeated availability failures. ``last_call``
records cache hit, attempts and error category for diagnostics.

Every vector is cached on disk by (model, dimension, input type, exact text), so re-running
ingestion or retrieval experiments does not pay for the same embedding twice. Keys include the
model, so vectors of different models can never be mixed through the cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from app.core.config import REPO_ROOT, Settings
from app.services.circuit_breaker import CircuitBreaker
from app.services.deadline import Deadline
from app.services.provider_http import RETRYABLE_KINDS, ProviderError, RetryPolicy, request_json

logger = logging.getLogger(__name__)

COHERE_BASE_URL = "https://api.cohere.com"
BATCH_SIZE = 96  # documented maximum texts per /v2/embed request
CACHE_PATH = REPO_ROOT / "data" / "processed" / "embedding_cache.jsonl"
# Cohere 498: invalid (deny-listed) token; 501: not implemented. Neither is temporary.
COHERE_STATUS_KINDS = {498: "auth", 501: "bad_request"}
# Failures that say the API is unavailable to us (count towards opening the breaker).
BREAKER_KINDS = RETRYABLE_KINDS | {"quota_exhausted"}
InputType = Literal["search_document", "search_query"]


class EmbeddingError(Exception):
    """``kind`` uses the provider error categories plus ``circuit_open``, ``deadline_exceeded``,
    ``bad_response`` (wrong count, dimension or a zero vector) and ``not_configured``."""

    def __init__(
        self,
        message: str,
        kind: str = "bad_response",
        status_code: int | None = None,
        attempts: int = 0,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code
        self.attempts = attempts
        self.retry_after_s = retry_after_s


@dataclass
class EmbedCallInfo:
    """What the last ``embed``/``embed_query`` call did. Measured, never estimated."""

    cache_hit: bool = False
    attempts: int = 0
    error_category: str | None = None
    status_code: int | None = None


def document_text(title: str, text: str) -> str:
    return f"title: {title} | text: {text}"


def l2_normalise(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        raise EmbeddingError("received a zero vector")
    return [v / norm for v in vector]


def embedding_policy(settings: Settings) -> RetryPolicy:
    return RetryPolicy(
        timeout_s=settings.cohere_timeout_s,
        max_attempts=settings.cohere_max_attempts,
        initial_delay_s=settings.cohere_retry_initial_delay_s,
        max_delay_s=settings.cohere_retry_max_delay_s,
        jitter_s=0.0,
        rate_limit_max_wait_s=settings.cohere_rate_limit_max_wait_s,
    )


class CohereEmbedder:
    def __init__(
        self,
        settings: Settings,
        http: httpx.Client | None = None,
        cache_path: Path | None = CACHE_PATH,
        sleep: Callable[[float], None] = time.sleep,
        breaker: CircuitBreaker | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if settings.cohere_api_key is None:
            raise EmbeddingError("COHERE_API_KEY is not set (backend/.env)", "not_configured")
        self.model = settings.cohere_embedding_model
        self.dimensions = settings.cohere_embedding_dimensions
        self.policy = embedding_policy(settings)
        self.breaker = breaker or CircuitBreaker(
            "cohere_embedding",
            settings.embedding_breaker_failure_threshold,
            settings.embedding_breaker_reset_s,
        )
        self._key = settings.cohere_api_key
        self._sleep = sleep
        self._http = http or (httpx.Client(transport=transport) if transport else httpx.Client())
        self._cache_path = cache_path
        self._cache: dict[str, list[float]] = self._load_cache()
        self.api_calls = 0
        self.input_tokens = 0
        self.last_call = EmbedCallInfo()

    # ------------------------------------------------------------------ cache
    def _key_for(self, text: str, input_type: InputType) -> str:
        return hashlib.sha256(f"{self.model}|{self.dimensions}|{input_type}|{text}".encode()).hexdigest()

    def _load_cache(self) -> dict[str, list[float]]:
        if self._cache_path is None or not self._cache_path.exists():
            return {}
        cache: dict[str, list[float]] = {}
        for line in self._cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                cache[entry["k"]] = entry["v"]
        return cache

    def _store(self, items: dict[str, list[float]]) -> None:
        self._cache.update(items)
        if self._cache_path is None:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._cache_path.open("a", encoding="utf-8") as f:
            for k, v in items.items():
                f.write(json.dumps({"k": k, "v": v}) + "\n")

    # ------------------------------------------------------------------ API
    def _call(self, texts: list[str], input_type: InputType, deadline: Deadline | None) -> list[list[float]]:
        if not self.breaker.allow():
            wait = self.breaker.retry_after_s()
            self.last_call.error_category = "circuit_open"
            raise EmbeddingError(
                "embedding calls are paused after repeated failures (circuit breaker open)",
                "circuit_open",
                retry_after_s=round(wait, 1) if wait is not None else None,
            )
        try:
            result = request_json(
                self._http,
                "POST",
                f"{COHERE_BASE_URL}/v2/embed",
                model=self.model,
                operation=f"embed:{input_type}",
                policy=self.policy,
                headers={"Authorization": f"Bearer {self._key.get_secret_value()}"},
                payload={
                    "model": self.model,
                    "texts": texts,
                    "input_type": input_type,
                    "embedding_types": ["float"],
                    "output_dimension": self.dimensions,
                    "truncate": "NONE",
                },
                deadline=deadline,
                sleep=self._sleep,
                status_kinds=COHERE_STATUS_KINDS,  # type: ignore[arg-type]
                provider="cohere",
            )
        except ProviderError as error:
            if error.kind in BREAKER_KINDS:
                self.breaker.record_failure()
            else:
                self.breaker.release()
            n = len(error.attempts)
            self.last_call.attempts += n
            self.last_call.error_category = error.kind
            self.last_call.status_code = error.status_code
            raise EmbeddingError(
                f"embed failed: {error} (status {error.status_code}, {error.kind}, "
                f"{n} attempt{'s' if n != 1 else ''})",
                error.kind,
                status_code=error.status_code,
                attempts=n,
                retry_after_s=error.retry_after_s,
            ) from error
        self.last_call.attempts += len(result.attempts)
        self.breaker.record_success()
        self.api_calls += 1
        meta = result.body.get("meta") or {}
        billed = meta.get("billed_units") or {} if isinstance(meta, dict) else {}
        self.input_tokens += int(billed.get("input_tokens") or 0) if isinstance(billed, dict) else 0
        embeddings = result.body.get("embeddings") or {}
        vectors = embeddings.get("float") if isinstance(embeddings, dict) else None
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            got = len(vectors) if isinstance(vectors, list) else 0
            self.last_call.error_category = "bad_response"
            raise EmbeddingError(f"asked for {len(texts)} embeddings, received {got}")
        for v in vectors:
            if not isinstance(v, list) or len(v) != self.dimensions:
                self.last_call.error_category = "bad_response"
                got = len(v) if isinstance(v, list) else 0
                raise EmbeddingError(f"expected {self.dimensions} dimensions, received {got}")
        return [l2_normalise(v) for v in vectors]

    def embed(
        self, texts: Sequence[str], input_type: InputType, deadline: Deadline | None = None
    ) -> list[list[float]]:
        """Embed texts as ``input_type``, using the cache where possible. Order is preserved."""
        keys = [self._key_for(t, input_type) for t in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in self._cache))
        self.last_call = EmbedCallInfo(cache_hit=not missing)
        by_key = {k: t for k, t in zip(keys, texts, strict=True)}
        for i in range(0, len(missing), BATCH_SIZE):
            batch_keys = missing[i : i + BATCH_SIZE]
            vectors = self._call([by_key[k] for k in batch_keys], input_type, deadline)
            self._store(dict(zip(batch_keys, vectors, strict=True)))
        return [self._cache[k] for k in keys]

    def embed_documents(self, items: Sequence[tuple[str, str]]) -> list[list[float]]:
        return self.embed([document_text(title, text) for title, text in items], "search_document")

    def embed_query(self, query: str, deadline: Deadline | None = None) -> list[float]:
        return self.embed([query], "search_query", deadline)[0]

    def embed_queries(self, queries: Sequence[str], deadline: Deadline | None = None) -> list[list[float]]:
        """Several queries in one batched request."""
        return self.embed(list(queries), "search_query", deadline)


def get_model(settings: Settings, http: httpx.Client | None = None, timeout_s: float = 15.0) -> dict:
    """``GET /v1/models/{model}`` (one request, no retries). Raises ProviderError."""
    if settings.cohere_api_key is None:
        raise ProviderError("not_configured", "COHERE_API_KEY is not set (backend/.env)")
    result = request_json(
        http or httpx.Client(),
        "GET",
        f"{COHERE_BASE_URL}/v1/models/{settings.cohere_embedding_model}",
        model=settings.cohere_embedding_model,
        operation="models.get",
        policy=RetryPolicy(timeout_s, 1, 0, 0, 0, 0),
        headers={"Authorization": f"Bearer {settings.cohere_api_key.get_secret_value()}"},
        status_kinds=COHERE_STATUS_KINDS,  # type: ignore[arg-type]
        provider="cohere",
    )
    return result.body
