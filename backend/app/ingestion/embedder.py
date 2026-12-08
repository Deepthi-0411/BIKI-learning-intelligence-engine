"""Gemini embeddings for documents and queries (one model and dimension for both).

Model: ``gemini-embedding-2`` (``GEMINI_EMBEDDING_MODEL``), 768 dimensions (``EMBEDDING_DIMENSIONS``,
fixed by the ``vector(768)`` column). Verified behaviour (2026-12-07, re-verified 2026-12-08):

* The model takes no ``task_type``. Asymmetric retrieval uses text prefixes instead: documents
  ``"title: {title} | text: {text}"``, queries ``"task: search result | query: {q}"``. These are
  exactly the inputs the stored ``knowledge_chunks`` vectors were computed from: on 2026-12-08
  three stored chunks re-embedded with this code scored cosine 1.000000 against the stored vectors.
* Passing a list of *strings* as ``contents`` returns ONE aggregated embedding. To get one vector
  per text each text is sent as its own ``types.Content``; the count is checked.
* With ``output_dimensionality=768`` vectors come back unit length; they are normalised again so
  cosine similarity equals the dot product.

Reliability (one logical call = one batch): the SDK's retries are disabled, so this loop is the
only retry layer: ``GEMINI_EMBEDDING_MAX_ATTEMPTS`` attempts with exponential backoff for
timeouts, connection errors, 5xx and per-minute 429s; a per-day quota, an invalid key, an unknown
model or a malformed request fails at once. Errors are classified exactly like generation errors
(``gemini_provider.classify``). Each attempt's timeout is cut to an optional request
:class:`Deadline`. A :class:`CircuitBreaker` refuses calls without any request after repeated
availability failures. ``last_call`` records cache hit, attempts and error category.

Every vector is cached on disk by (model, dimension, exact prefixed text), the same key the
pre-migration embedder used, so earlier cache entries keep working and re-runs never pay twice.
Keys include the model, so vectors of different models can never be mixed through the cache.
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
from typing import Any

from app.core.config import REPO_ROOT, Settings
from app.services.circuit_breaker import CircuitBreaker
from app.services.deadline import MIN_ATTEMPT_S, Deadline
from app.services.provider_http import RETRYABLE_KINDS, ProviderError

logger = logging.getLogger(__name__)

BATCH_SIZE = 16
CACHE_PATH = REPO_ROOT / "data" / "processed" / "embedding_cache.jsonl"
# Failures that say the API is unavailable to us (count towards opening the breaker).
BREAKER_KINDS = RETRYABLE_KINDS | {"quota_exhausted"}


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


def query_text(query: str) -> str:
    return f"task: search result | query: {query}"


def l2_normalise(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        raise EmbeddingError("received a zero vector")
    return [v / norm for v in vector]


class GeminiEmbedder:
    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        cache_path: Path | None = CACHE_PATH,
        sleep: Callable[[float], None] = time.sleep,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.model = settings.gemini_embedding_model
        self.dimensions = settings.embedding_dimensions
        self.timeout_s = settings.gemini_embedding_timeout_s
        self.max_attempts = settings.gemini_embedding_max_attempts
        self.initial_delay_s = settings.gemini_embedding_retry_initial_delay_s
        self.max_delay_s = settings.gemini_embedding_retry_max_delay_s
        self.rate_limit_max_wait_s = settings.gemini_rate_limit_max_wait_s
        self.breaker = breaker or CircuitBreaker(
            "gemini_embedding",
            settings.embedding_breaker_failure_threshold,
            settings.embedding_breaker_reset_s,
        )
        self._sleep = sleep
        if client is None:
            from app.services.gemini_provider import build_sdk_client

            try:
                client = build_sdk_client(settings)
            except ProviderError as exc:
                raise EmbeddingError(str(exc), "not_configured") from exc
        self._client = client
        self._cache_path = cache_path
        self._cache: dict[str, list[float]] = self._load_cache()
        self.api_calls = 0
        self.input_tokens = 0
        self.last_call = EmbedCallInfo()

    # ------------------------------------------------------------------ cache
    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}|{self.dimensions}|{text}".encode()).hexdigest()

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
    def _backoff(self, attempt: int, retry_after_s: float | None) -> float:
        delay = min(self.max_delay_s, self.initial_delay_s * 2 ** (attempt - 1))
        return max(delay, retry_after_s or 0.0)

    def _call(self, texts: list[str], deadline: Deadline | None = None) -> list[list[float]]:
        from google.genai import types

        from app.services.gemini_provider import classify, http_options

        if not self.breaker.allow():
            wait = self.breaker.retry_after_s()
            self.last_call.error_category = "circuit_open"
            raise EmbeddingError(
                "embedding calls are paused after repeated failures (circuit breaker open)",
                "circuit_open",
                retry_after_s=round(wait, 1) if wait is not None else None,
            )
        contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]
        attempt = 0
        while True:
            timeout = float(self.timeout_s)
            if deadline is not None:
                if not deadline.can_start_attempt():
                    self.breaker.release()
                    self.last_call.error_category = "deadline_exceeded"
                    raise EmbeddingError(
                        "the request deadline left too little time for an embedding attempt",
                        "deadline_exceeded",
                        attempts=attempt,
                    )
                timeout = min(timeout, deadline.remaining())
            attempt += 1
            self.last_call.attempts += 1
            config = types.EmbedContentConfig(
                output_dimensionality=self.dimensions, http_options=http_options(timeout)
            )
            try:
                response = self._client.models.embed_content(
                    model=self.model, contents=contents, config=config
                )
                break
            except Exception as exc:
                error, _ = classify(exc)
                code = error.status_code
                retryable = error.kind in RETRYABLE_KINDS and not (
                    error.kind == "rate_limited"
                    and error.retry_after_s is not None
                    and error.retry_after_s > self.rate_limit_max_wait_s
                )
                delay = self._backoff(attempt, error.retry_after_s)
                out_of_time = deadline is not None and deadline.remaining() < delay + MIN_ATTEMPT_S
                if not retryable or attempt >= self.max_attempts or out_of_time:
                    if error.kind in BREAKER_KINDS:
                        self.breaker.record_failure()
                    else:
                        self.breaker.release()
                    self.last_call.error_category = error.kind
                    self.last_call.status_code = code
                    stopped = (
                        " (retries stopped by the request deadline)" if retryable and out_of_time else ""
                    )
                    raise EmbeddingError(
                        f"embed_content failed: {type(exc).__name__} (status {code}, {error.kind}, "
                        f"{attempt} attempt{'s' if attempt != 1 else ''}){stopped}",
                        error.kind,
                        status_code=code,
                        attempts=attempt,
                        retry_after_s=error.retry_after_s,
                    ) from exc
                logger.warning(
                    "embedding call failed, retrying",
                    extra={
                        "event": "embedding_retry",
                        "status": code,
                        "kind": error.kind,
                        "attempt": attempt,
                        "delay_s": delay,
                    },
                )
                self._sleep(delay)
        self.breaker.record_success()
        self.api_calls += 1
        usage = getattr(response, "usage_metadata", None)
        self.input_tokens += getattr(usage, "prompt_token_count", 0) or 0
        embeddings = getattr(response, "embeddings", None) or []
        if len(embeddings) != len(texts):
            self.last_call.error_category = "bad_response"
            raise EmbeddingError(f"asked for {len(texts)} embeddings, received {len(embeddings)}")
        vectors = [list(getattr(e, "values", None) or []) for e in embeddings]
        for v in vectors:
            if len(v) != self.dimensions:
                self.last_call.error_category = "bad_response"
                raise EmbeddingError(f"expected {self.dimensions} dimensions, received {len(v)}")
        return [l2_normalise(v) for v in vectors]

    def embed(self, texts: Sequence[str], deadline: Deadline | None = None) -> list[list[float]]:
        """Embed already-prefixed texts, using the cache where possible. Order is preserved."""
        keys = [self._key(t) for t in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in self._cache))
        self.last_call = EmbedCallInfo(cache_hit=not missing)
        by_key = {k: t for k, t in zip(keys, texts, strict=True)}
        for i in range(0, len(missing), BATCH_SIZE):
            batch_keys = missing[i : i + BATCH_SIZE]
            vectors = self._call([by_key[k] for k in batch_keys], deadline)
            self._store(dict(zip(batch_keys, vectors, strict=True)))
        return [self._cache[k] for k in keys]

    def embed_uncached(self, texts: Sequence[str], deadline: Deadline | None = None) -> list[list[float]]:
        """Embed already-prefixed texts through the API, bypassing (and not writing) the cache.

        For verification only (``scripts.reembed --from-legacy`` spot check)."""
        self.last_call = EmbedCallInfo()
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH_SIZE):
            out.extend(self._call(list(texts[i : i + BATCH_SIZE]), deadline))
        return out

    def embed_documents(self, items: Sequence[tuple[str, str]]) -> list[list[float]]:
        return self.embed([document_text(title, text) for title, text in items])

    def embed_query(self, query: str, deadline: Deadline | None = None) -> list[float]:
        return self.embed([query_text(query)], deadline)[0]

    def embed_queries(self, queries: Sequence[str], deadline: Deadline | None = None) -> list[list[float]]:
        """Several queries in one batched request."""
        return self.embed([query_text(q) for q in queries], deadline)
