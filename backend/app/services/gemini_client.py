"""Gemini text generation with JSON output, a timeout, bounded retries and measured usage.

Verified behaviour (google-genai 3.7, 2026-12-07):

* Structured output: ``response_mime_type="application/json"`` + ``response_json_schema``.
* ``HttpOptions.timeout`` (ms) is also sent to the server as ``X-Server-Timeout``; the server
  rejects deadlines under 10 s with a 400. A slow call ends as ``httpx.TimeoutException``
  (client side) or ``504 DEADLINE_EXCEEDED`` (server side): both are reported as ``timeout``.
* Under load the API answers ``503 UNAVAILABLE`` ("high demand"). It is transient.
* The SDK retries some failures on its own. That is switched off (``attempts=1``) so retries
  are bounded, counted and reported here instead.

Every failure surfaces as :class:`ProviderError` with a ``kind``, never as a fabricated answer.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from app.core.config import Settings

logger = logging.getLogger(__name__)

ProviderErrorKind = Literal[
    "timeout", "rate_limited", "unavailable", "rejected", "blocked", "empty", "not_configured"
]
TRANSIENT_KINDS: frozenset[str] = frozenset({"rate_limited", "unavailable"})
BACKOFF_S = 2.0
STARTUP_CHECK_TIMEOUT_MS = 15_000


class ProviderError(Exception):
    def __init__(self, kind: ProviderErrorKind, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code
        self.retries = 0  # retries made before giving up (set by GeminiClient)


@dataclass
class Usage:
    """Token counts as reported by the API. ``None`` when the response omits a value."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    thoughts_tokens: int | None = None

    def add(self, other: Usage) -> Usage:
        def plus(a: int | None, b: int | None) -> int | None:
            return None if a is None and b is None else (a or 0) + (b or 0)

        return Usage(
            plus(self.input_tokens, other.input_tokens),
            plus(self.output_tokens, other.output_tokens),
            plus(self.thoughts_tokens, other.thoughts_tokens),
        )


@dataclass
class GenerationResult:
    text: str
    model_version: str | None
    finish_reason: str | None
    usage: Usage
    latency_ms: float
    retries: int


@dataclass
class ModelCheck:
    model_id: str
    role: str
    ok: bool
    resolved_name: str | None = None
    supported_actions: list[str] = field(default_factory=list)
    error: str | None = None


def classify(exc: BaseException) -> ProviderError:
    """Map an SDK/transport exception to a ProviderError (without leaking request details)."""
    import httpx

    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, httpx.TimeoutException):
        return ProviderError("timeout", "the model did not respond within the timeout")
    if isinstance(exc, httpx.TransportError):
        return ProviderError("unavailable", f"network error: {type(exc).__name__}")
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        if code in (408, 504):
            return ProviderError("timeout", "the model did not respond within the timeout", code)
        if code == 429:
            return ProviderError("rate_limited", "rate limit or quota exceeded", code)
        if code >= 500:
            return ProviderError("unavailable", f"the model service is unavailable ({code})", code)
        return ProviderError("rejected", f"the request was rejected ({code})", code)
    return ProviderError("unavailable", f"unexpected provider error: {type(exc).__name__}")


def _usage(response: Any) -> Usage:
    u = getattr(response, "usage_metadata", None)
    if u is None:
        return Usage()
    return Usage(
        getattr(u, "prompt_token_count", None),
        getattr(u, "candidates_token_count", None),
        getattr(u, "thoughts_token_count", None),
    )


class GeminiClient:
    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = settings.gemini_generation_model
        self.max_output_tokens = settings.gemini_max_output_tokens
        self.max_retries = settings.gemini_max_retries
        self._sleep = sleep
        if client is None:
            if settings.gemini_api_key is None:
                raise ProviderError("not_configured", "GEMINI_API_KEY is not set (backend/.env)")
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=settings.gemini_api_key.get_secret_value(),
                http_options=types.HttpOptions(
                    timeout=settings.gemini_timeout_s * 1000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        self._client = client

    def generate_json(
        self, *, system_instruction: str, contents: str, response_json_schema: dict[str, Any]
    ) -> GenerationResult:
        """One logical generation call; retried at most ``max_retries`` times on 429/5xx."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_json_schema=response_json_schema,
            max_output_tokens=self.max_output_tokens,
        )
        started = time.perf_counter()
        retries = 0
        while True:
            try:
                response = self._client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
                break
            except Exception as exc:
                error = classify(exc)
                if error.kind not in TRANSIENT_KINDS or retries >= self.max_retries:
                    error.retries = retries
                    raise error from exc
                retries += 1
                delay = BACKOFF_S * 2 ** (retries - 1)
                logger.warning(
                    "generation failed, retrying",
                    extra={
                        "event": "generation_retry",
                        "kind": error.kind,
                        "status": error.status_code,
                        "attempt": retries,
                        "delay_s": delay,
                    },
                )
                self._sleep(delay)

        latency_ms = (time.perf_counter() - started) * 1000
        candidates = getattr(response, "candidates", None) or []
        finish = getattr(candidates[0], "finish_reason", None) if candidates else None
        finish_reason = getattr(finish, "name", None) or (str(finish) if finish is not None else None)
        text = getattr(response, "text", None) or ""
        if not text.strip():
            blocked = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            kind: ProviderErrorKind = (
                "blocked" if blocked or finish_reason in ("SAFETY", "PROHIBITED_CONTENT") else "empty"
            )
            error = ProviderError(kind, f"the model returned no text (finish_reason={finish_reason})")
            error.retries = retries
            raise error
        return GenerationResult(
            text=text,
            model_version=getattr(response, "model_version", None),
            finish_reason=finish_reason,
            usage=_usage(response),
            latency_ms=latency_ms,
            retries=retries,
        )


def check_models(settings: Settings, client: Any | None = None) -> list[ModelCheck]:
    """``models.get`` for the generation and embedding models. Never raises."""
    if client is None:
        if settings.gemini_api_key is None:
            return [
                ModelCheck(m, role, False, error="GEMINI_API_KEY is not set")
                for role, m in (
                    ("generation", settings.gemini_generation_model),
                    ("embedding", settings.gemini_embedding_model),
                )
            ]
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(),
            http_options=types.HttpOptions(
                timeout=STARTUP_CHECK_TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1)
            ),
        )
    required = {"generation": "generateContent", "embedding": "embedContent"}
    results: list[ModelCheck] = []
    for role, model_id in (
        ("generation", settings.gemini_generation_model),
        ("embedding", settings.gemini_embedding_model),
    ):
        try:
            model = client.models.get(model=model_id)
        except Exception as exc:
            results.append(
                ModelCheck(model_id, role, False, error=f"{classify(exc).kind}: {type(exc).__name__}")
            )
            continue
        actions = list(getattr(model, "supported_actions", None) or [])
        ok = not actions or required[role] in actions
        results.append(
            ModelCheck(
                model_id,
                role,
                ok,
                getattr(model, "name", None),
                actions,
                None if ok else f"does not support {required[role]}",
            )
        )
    return results
