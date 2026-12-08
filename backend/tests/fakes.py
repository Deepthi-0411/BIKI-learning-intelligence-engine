"""Test doubles for the Groq and Cohere APIs. Deterministic, offline, no API key needed.

Both are ``httpx.MockTransport`` endpoints that answer with the documented JSON shapes, so the
real clients (request building, retries, deadlines, parsing, diagnostics) run unchanged; only
the network is replaced. These are mocked tests, not evidence of real-model behaviour.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

DIM = 768
TEST_KEY = "test-key-not-real"


def bag_of_words_vector(text: str, dim: int = DIM) -> list[float]:
    """Hash each word into a bucket: texts sharing words get a high cosine similarity."""
    v = [0.0] * dim
    for word in re.findall(r"[a-z]+", text.lower()):
        v[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim] += 1.0
    if not any(v):
        v[0] = 1.0
    return v


@dataclass
class HttpError:
    """A scripted error response: status, headers (e.g. retry-after) and an error type."""

    code: int
    headers: dict[str, str] = field(default_factory=dict)
    error_type: str = "scripted_error"
    error_code: str | None = None  # Groq's error.code, e.g. json_validate_failed
    message: str = "scripted error"
    failed_generation: str | None = None  # Groq's rejected structured output

    def response(self) -> httpx.Response:
        error: dict[str, Any] = {"message": self.message, "type": self.error_type}
        if self.error_code is not None:
            error["code"] = self.error_code
        if self.failed_generation is not None:
            error["failed_generation"] = self.failed_generation
        return httpx.Response(self.code, json={"error": error}, headers=self.headers)


def schema_rejected(failed_generation: str | None = None) -> HttpError:
    """Groq's structured-output failure as received live on 2026-12-08
    (groq_400_repro_20261208T022040Z.json): HTTP 400, type invalid_request_error, code
    json_validate_failed, this message; failed_generation was present and empty."""
    return HttpError(
        400,
        error_type="invalid_request_error",
        error_code="json_validate_failed",
        message="Failed to validate JSON. Please adjust your prompt. "
        "See 'failed_generation' for more details.",
        failed_generation=failed_generation,
    )


def rate_limited(retry_after: float | None = None, **extra: str) -> HttpError:
    headers = {"x-ratelimit-remaining-requests": "0", **extra}
    if retry_after is not None:
        headers["retry-after"] = str(retry_after)
    return HttpError(429, headers, "rate_limit_exceeded")


# --------------------------------------------------------------------------- Groq


@dataclass
class GenResponse:
    """A scripted 200 chat completion."""

    text: str
    finish_reason: str = "stop"
    usage: tuple[int | None, int | None, int | None] = (100, 50, 20)  # prompt, completion, reasoning
    model: str | None = None  # None: echo the model of the request
    headers: dict[str, str] = field(default_factory=dict)  # e.g. x-ratelimit-* on a success


class MockGroq:
    """Plays a script against ``GroqClient`` over ``POST /openai/v1/chat/completions``.

    Script items: ``GenResponse`` (200), ``HttpError`` or an exception instance (raised as a
    transport error, e.g. ``httpx.ReadTimeout``). ``GET /models`` lists ``model_ids``.
    """

    def __init__(self, *script: Any, model_ids: tuple[str, ...] = ("openai/gpt-oss-120b",)) -> None:
        self.script = list(script)
        self.model_ids = model_ids
        self.requests: list[httpx.Request] = []
        self.timeouts: list[Any] = []
        self.sleeps: list[float] = []
        # Called with each request while it is "in flight" (e.g. to advance a fake clock).
        self.on_request: Callable[[httpx.Request], None] | None = None
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.timeouts.append(request.extensions.get("timeout"))
        if self.on_request is not None:
            self.on_request(request)
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [{"id": m} for m in self.model_ids]})
        if not self.script:
            raise AssertionError("MockGroq script exhausted: more requests than expected")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, HttpError):
            return item.response()
        sent = json.loads(request.content)
        u_in, u_out, u_reason = item.usage
        usage: dict[str, Any] = {
            k: v for k, v in (("prompt_tokens", u_in), ("completion_tokens", u_out)) if v is not None
        }
        if u_reason is not None:
            usage["completion_tokens_details"] = {"reasoning_tokens": u_reason}
        body = {
            "id": f"chatcmpl-{len(self.requests)}",
            "object": "chat.completion",
            "model": item.model or sent["model"],
            "system_fingerprint": "fp_test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": item.text, "reasoning": "hidden"},
                    "finish_reason": item.finish_reason,
                }
            ],
            "usage": usage,
            "x_groq": {"id": f"req_{len(self.requests)}"},
        }
        return httpx.Response(200, json=body, headers=item.headers)

    def completions(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path.endswith("/chat/completions")]

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.completions()]

    def models_sent(self) -> list[str]:
        return [b["model"] for b in self.bodies()]


class MockOpenAI:
    """OpenAI's model-list and Chat Completions endpoints with the same script format as MockGroq."""

    def __init__(self, *script: Any, model_ids: tuple[str, ...] = ("gpt-6-luna",)) -> None:
        self.script = list(script)
        self.model_ids = model_ids
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [{"id": m} for m in self.model_ids]})
        if not self.script:
            raise AssertionError("MockOpenAI script exhausted: more requests than expected")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, HttpError):
            return item.response()
        sent = json.loads(request.content)
        u_in, u_out, u_reason = item.usage
        usage: dict[str, Any] = {
            k: v for k, v in (("prompt_tokens", u_in), ("completion_tokens", u_out)) if v is not None
        }
        if u_reason is not None:
            usage["completion_tokens_details"] = {"reasoning_tokens": u_reason}
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{len(self.requests)}",
                "object": "chat.completion",
                "model": item.model or sent["model"],
                "system_fingerprint": "fp_openai_test",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": item.text},
                        "finish_reason": item.finish_reason,
                    }
                ],
                "usage": usage,
            },
            headers=item.headers,
        )

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests if r.method == "POST"]


def system_of(body: dict[str, Any]) -> str:
    return body["messages"][0]["content"]


def contents_of(body: dict[str, Any]) -> str:
    return body["messages"][1]["content"]


# --------------------------------------------------------------------------- Cohere


class MockCohere:
    """``POST /v2/embed`` and ``GET /v1/models/{model}`` for ``CohereEmbedder``.

    Scripted failures (``HttpError`` or exception instances) are used first, one per request;
    after that every request succeeds with bag-of-words vectors of ``dim`` values.
    """

    def __init__(
        self,
        *failures: Any,
        dim: int = DIM,
        drop_one: bool = False,
        known_models: tuple[str, ...] = ("embed-v5.0-fast",),
    ) -> None:
        self.failures = list(failures)
        self.dim = dim
        self.drop_one = drop_one
        self.known_models = known_models
        self.requests: list[httpx.Request] = []
        self.timeouts: list[Any] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.timeouts.append(request.extensions.get("timeout"))
        if request.method == "GET" and "/v1/models/" in request.url.path:
            model = request.url.path.rsplit("/", 1)[-1]
            if model not in self.known_models:
                return HttpError(404, error_type="not_found").response()
            return httpx.Response(200, json={"name": model, "endpoints": ["embed"], "is_deprecated": False})
        if self.failures:
            item = self.failures.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item.response()
        body = json.loads(request.content)
        texts = body["texts"]
        vectors = [bag_of_words_vector(t, self.dim) for t in texts]
        if self.drop_one:
            vectors = vectors[:-1]
        return httpx.Response(
            200,
            json={
                "id": f"emb-{len(self.requests)}",
                "embeddings": {"float": vectors},
                "texts": texts,
                "meta": {"billed_units": {"input_tokens": sum(len(t) // 4 for t in texts)}},
            },
        )

    def embed_bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests if r.url.path.endswith("/v2/embed")]

    def calls(self) -> list[list[str]]:
        return [b["texts"] for b in self.embed_bodies()]
