"""Test doubles for the Gemini API (google-genai SDK surface). Deterministic, offline, no key needed.

``MockGemini`` stands in for the SDK client passed to ``GeminiClient`` / ``GeminiEmbedder``:
``client.models.generate_content``, ``client.models.embed_content`` and ``client.models.list``
answer with the documented response shapes, and scripted failures are raised as the SDK's own
``google.genai.errors.APIError`` subclasses (or transport exceptions such as ``httpx.ReadTimeout``),
so the real clients (retries, pacing, cooldown, deadlines, parsing, diagnostics) run unchanged.
These are mocked tests, not evidence of real-model behaviour (see tests/live/).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from google.genai import errors

DIM = 768
TEST_KEY = "test-key-not-real"
GEN_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.5-flash"
EMBED_MODEL = "gemini-embedding-2"
PER_DAY_QUOTA = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
PER_MINUTE_QUOTA = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"


def bag_of_words_vector(text: str, dim: int = DIM) -> list[float]:
    """Hash each word into a bucket: texts sharing words get a high cosine similarity.

    The fixed embedding prefixes ("title", "text", "task", "search", "result", "query") are ignored,
    so a query and a document are compared on their content words only.
    """
    v = [0.0] * dim
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in {"title", "text", "task", "search", "result", "query"}:
            continue
        v[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim] += 1.0
    if not any(v):
        v[0] = 1.0
    return v


@dataclass
class HttpError:
    """A scripted API error: HTTP code, Google status, retry delay and quota ids."""

    code: int
    status: str = "UNAVAILABLE"
    message: str = "scripted error"
    retry_delay_s: float | None = None
    quota_ids: tuple[str, ...] = ()

    def exception(self) -> errors.APIError:
        details: list[dict[str, Any]] = []
        if self.quota_ids:
            details.append(
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": q} for q in self.quota_ids],
                }
            )
        if self.retry_delay_s is not None:
            details.append(
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": f"{self.retry_delay_s}s"}
            )
        body = {
            "error": {"code": self.code, "message": self.message, "status": self.status, "details": details}
        }
        cls = errors.ServerError if self.code >= 500 else errors.ClientError
        return cls(self.code, body)


def unavailable() -> HttpError:
    return HttpError(503, "UNAVAILABLE", "The model is overloaded. Please try again later.")


def rate_limited(retry_after: float | None = None) -> HttpError:
    """A per-minute 429 with ``RetryInfo.retryDelay`` (as Gemini sends it)."""
    return HttpError(429, "RESOURCE_EXHAUSTED", "rate limit", retry_after, (PER_MINUTE_QUOTA,))


def daily_quota_exhausted() -> HttpError:
    return HttpError(429, "RESOURCE_EXHAUSTED", "quota exceeded", 3600.0, (PER_DAY_QUOTA,))


@dataclass
class GenResponse:
    """A scripted successful ``generate_content`` response."""

    text: str
    finish_reason: str = "STOP"
    usage: tuple[int | None, int | None, int | None] = (100, 50, 20)  # prompt, candidates, thoughts
    model: str | None = None  # None: echo the model of the request

    def response(self, model: str, n: int) -> Any:
        u_in, u_out, u_thought = self.usage
        return SimpleNamespace(
            text=self.text,
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=self.finish_reason))],
            usage_metadata=SimpleNamespace(
                prompt_token_count=u_in, candidates_token_count=u_out, thoughts_token_count=u_thought
            ),
            model_version=self.model or model,
            response_id=f"resp-{n}",
            sdk_http_response=SimpleNamespace(headers={"x-goog-request-id": f"req-{n}"}),
        )


@dataclass
class _Models:
    owner: MockGemini

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        return self.owner._generate(model, contents, config)

    def embed_content(self, *, model: str, contents: Any, config: Any) -> Any:
        return self.owner._embed(model, contents, config)

    def list(self) -> list[Any]:
        return [
            SimpleNamespace(name=f"models/{m}", supported_actions=list(actions))
            for m, actions in self.owner.model_list.items()
        ]


@dataclass
class MockGemini:
    """Plays a generation script and serves embeddings.

    ``script`` items for ``generate_content``: ``GenResponse``, ``HttpError`` or an exception
    instance (raised as is, e.g. ``httpx.ReadTimeout``). A dict ``{model: [items]}`` scripts each
    model separately (for router tests). ``embed_failures`` are consumed one per ``embed_content``
    call before embeddings succeed with bag-of-words vectors of ``dim`` values.
    """

    script: list[Any] | dict[str, list[Any]] = field(default_factory=list)
    embed_failures: list[Any] = field(default_factory=list)
    dim: int = DIM
    drop_one: bool = False
    model_list: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            GEN_MODEL: ("generateContent", "countTokens"),
            FALLBACK_MODEL: ("generateContent", "countTokens"),
            EMBED_MODEL: ("embedContent", "countTokens"),
        }
    )
    on_request: Callable[[dict[str, Any]], None] | None = None

    def __post_init__(self) -> None:
        self.models = _Models(self)
        self.requests: list[dict[str, Any]] = []  # one per generate_content call
        self.embed_requests: list[dict[str, Any]] = []
        self.sleeps: list[float] = []

    # ------------------------------------------------------------------ generation
    def _next(self, model: str) -> Any:
        queue = self.script.get(model, []) if isinstance(self.script, dict) else self.script
        if not queue:
            raise AssertionError(f"MockGemini script exhausted for {model}: more requests than expected")
        return queue.pop(0)

    def _generate(self, model: str, contents: Any, config: Any) -> Any:
        timeout_ms = getattr(getattr(config, "http_options", None), "timeout", None)
        thinking = getattr(config, "thinking_config", None)
        call = {
            "model": model,
            "contents": contents,
            "system": getattr(config, "system_instruction", None),
            "schema": getattr(config, "response_json_schema", None),
            "max_output_tokens": getattr(config, "max_output_tokens", None),
            "thinking_level": getattr(getattr(thinking, "thinking_level", None), "value", None)
            or getattr(thinking, "thinking_level", None),
            "timeout_s": timeout_ms / 1000 if timeout_ms else None,
        }
        self.requests.append(call)
        if self.on_request is not None:
            self.on_request(call)
        item = self._next(model)
        if isinstance(item, HttpError):
            raise item.exception()
        if isinstance(item, BaseException):
            raise item
        return item.response(model, len(self.requests))

    def bodies(self) -> list[dict[str, Any]]:
        return self.requests

    def models_sent(self) -> list[str]:
        return [r["model"] for r in self.requests]

    @property
    def timeouts(self) -> list[float | None]:
        return [r["timeout_s"] for r in self.requests]

    # ------------------------------------------------------------------ embeddings
    def _embed(self, model: str, contents: Any, config: Any) -> Any:
        texts = [c.parts[0].text for c in contents]
        timeout_ms = getattr(getattr(config, "http_options", None), "timeout", None)
        self.embed_requests.append(
            {
                "model": model,
                "texts": texts,
                "dims": getattr(config, "output_dimensionality", None),
                "timeout_s": timeout_ms / 1000 if timeout_ms else None,
            }
        )
        if self.embed_failures:
            item = self.embed_failures.pop(0)
            if isinstance(item, HttpError):
                raise item.exception()
            raise item
        if model not in self.model_list:
            raise HttpError(404, "NOT_FOUND", "model not found").exception()
        vectors = [bag_of_words_vector(t, self.dim) for t in texts]
        if self.drop_one:
            vectors = vectors[:-1]
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=v) for v in vectors],
            usage_metadata=SimpleNamespace(prompt_token_count=sum(len(t) // 4 for t in texts)),
        )

    def calls(self) -> list[list[str]]:
        """The texts of each embed_content request (already prefixed)."""
        return [r["texts"] for r in self.embed_requests]


def system_of(body: dict[str, Any]) -> str:
    return body["system"]


def contents_of(body: dict[str, Any]) -> str:
    return body["contents"]


def mock_gemini(*script: Any, **kwargs: Any) -> MockGemini:
    """``MockGemini`` with a positional script: ``mock_gemini(GenResponse(...), unavailable())``."""
    return MockGemini(script=list(script), **kwargs)
