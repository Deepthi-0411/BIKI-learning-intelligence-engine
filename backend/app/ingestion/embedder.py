"""Gemini embeddings for documents and queries (one configuration for both).

Verified behaviour of ``gemini-embedding-2`` (2026-12-07, see ASSESSMENT_ANALYSIS §5):

* It takes no ``task_type``. Asymmetric retrieval uses text prefixes instead:
  documents ``"title: {title} | text: {text}"``, queries ``"task: search result | query: {q}"``.
* Passing a list of *strings* as ``contents`` returns ONE aggregated embedding. To get one vector
  per text, each text is sent as its own ``types.Content``. The embedder checks the count.
* With ``output_dimensionality=768`` the returned vectors are unit length; they are normalised
  again anyway so cosine similarity equals the dot product.

Transient failures (429 and 5xx) are retried with exponential backoff, a bounded number of
times. Every vector is cached on disk by (model, dimension, exact input text), so re-running
ingestion or retrieval experiments does not pay for the same embedding twice.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from app.core.config import REPO_ROOT, Settings

logger = logging.getLogger(__name__)

BATCH_SIZE = 16
MAX_ATTEMPTS = 4
BACKOFF_S = 2.0
REQUEST_TIMEOUT_MS = 60_000
CACHE_PATH = REPO_ROOT / "data" / "processed" / "embedding_cache.jsonl"


class EmbeddingError(Exception):
    pass


def document_text(title: str, text: str) -> str:
    return f"title: {title} | text: {text}"


def query_text(query: str) -> str:
    return f"task: search result | query: {query}"


def l2_normalise(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        raise EmbeddingError("received a zero vector")
    return [v / norm for v in vector]


def _status_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


class GeminiEmbedder:
    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        cache_path: Path | None = CACHE_PATH,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = settings.gemini_embedding_model
        self.dimensions = settings.embedding_dimensions
        self._sleep = sleep
        if client is None:
            if settings.gemini_api_key is None:
                raise EmbeddingError("GEMINI_API_KEY is not set (backend/.env)")
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=settings.gemini_api_key.get_secret_value(),
                http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
            )
        self._client = client
        self._cache_path = cache_path
        self._cache: dict[str, list[float]] = self._load_cache()
        self.api_calls = 0
        self.prompt_tokens = 0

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
    def _call(self, texts: list[str]) -> list[list[float]]:
        from google.genai import types

        contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]
        config = types.EmbedContentConfig(output_dimensionality=self.dimensions)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._client.models.embed_content(
                    model=self.model, contents=contents, config=config
                )
                break
            except Exception as exc:
                code = _status_code(exc)
                transient = code == 429 or (code is not None and code >= 500)
                if not transient or attempt == MAX_ATTEMPTS:
                    raise EmbeddingError(
                        f"embed_content failed: {type(exc).__name__} (status {code})"
                    ) from exc
                delay = BACKOFF_S * 2 ** (attempt - 1)
                logger.warning(
                    "embedding call failed, retrying",
                    extra={"event": "embedding_retry", "status": code, "attempt": attempt, "delay_s": delay},
                )
                self._sleep(delay)
        self.api_calls += 1
        usage = getattr(response, "usage_metadata", None)
        self.prompt_tokens += getattr(usage, "prompt_token_count", 0) or 0
        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise EmbeddingError(f"asked for {len(texts)} embeddings, received {len(embeddings)}")
        vectors = [list(e.values or []) for e in embeddings]
        for v in vectors:
            if len(v) != self.dimensions:
                raise EmbeddingError(f"expected {self.dimensions} dimensions, received {len(v)}")
        return [l2_normalise(v) for v in vectors]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed already-prefixed texts, using the cache where possible. Order is preserved."""
        keys = [self._key(t) for t in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in self._cache))
        by_key = {k: t for k, t in zip(keys, texts, strict=True)}
        for i in range(0, len(missing), BATCH_SIZE):
            batch_keys = missing[i : i + BATCH_SIZE]
            vectors = self._call([by_key[k] for k in batch_keys])
            self._store(dict(zip(batch_keys, vectors, strict=True)))
        return [self._cache[k] for k in keys]

    def embed_documents(self, items: Sequence[tuple[str, str]]) -> list[list[float]]:
        return self.embed([document_text(title, text) for title, text in items])

    def embed_query(self, query: str) -> list[float]:
        return self.embed([query_text(query)])[0]
