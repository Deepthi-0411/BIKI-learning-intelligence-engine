"""Groq text generation with structured (JSON-schema) output.

Endpoint: ``POST https://api.groq.com/openai/v1/chat/completions`` (Groq's OpenAI-compatible API),
called with ``httpx`` so retries, the request deadline and per-attempt diagnostics are ours
(``provider_http``). Documented behaviour used here (console.groq.com/docs, read 2026-12-07):

* ``openai/gpt-oss-120b`` is a production model (131,072-token context, 65,536 max completion
  tokens) and supports ``response_format = {"type": "json_schema", "json_schema": {"name",
  "schema", "strict": true}}``. Strict mode needs every property ``required`` and
  ``additionalProperties: false`` on every object; :func:`strict_schema` adds the latter.
  Streaming and tool use are not supported together with structured outputs (not used here).
* ``reasoning_effort`` (``low`` / ``medium`` / ``high``) applies to GPT-OSS models; the reasoning
  text comes back in ``message.reasoning`` and is never shown or stored.
* ``max_completion_tokens`` caps the completion (``max_tokens`` is deprecated). The tutor uses a
  conservative configurable default; retrieval-only helper calls can request a smaller cap.
* A 429 carries ``retry-after`` (seconds) and ``x-ratelimit-*`` headers; they are honoured and
  recorded. 498 means the flex tier is at capacity (retried like 503).
* Rate-limit cooldown: a call that ends on a 429 with ``retry-after`` (tokens-per-minute limits
  answer about 20 s) starts a cooldown on this client. Until it ends, a new call (the answer
  after a rate-limited rewrite or concept query, or the next message) first waits for it when
  the wait fits ``GROQ_RATE_LIMIT_MAX_WAIT_S`` and the request deadline; otherwise it fails at
  once as ``rate_limited`` **without sending a request**, with the seconds left. One client is
  shared by the rewriter, the concept query and the tutor, so the cooldown covers all three.

The system prompt and the user content are sent unchanged as ``system`` and ``user`` messages.
Failures surface as :class:`ProviderError`; nothing here fabricates an answer.
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import httpx

from app.core.config import Settings
from app.services.deadline import MIN_ATTEMPT_S, Deadline
from app.services.provider_http import Attempt, ProviderError, RetryPolicy, request_json

logger = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Groq 498: "flex tier at capacity" (temporary); everything else follows the common mapping.
GROQ_STATUS_KINDS = {498: "unavailable"}


@dataclass
class Usage:
    """Token counts as reported by the API. ``None`` when the response omits a value."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    thoughts_tokens: int | None = None  # reasoning tokens, when the API reports them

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
    model_requested: str
    model_used: str  # the ``model`` field of the response: the model that served the request
    model_version: str | None  # ``system_fingerprint`` of the response
    response_id: str | None
    finish_reason: str | None
    usage: Usage
    latency_ms: float
    attempts: list[Attempt]
    request_id: str | None = None  # ``x_groq.id``
    provider: str = "groq"
    provider_fallback_reason: str | None = None

    @property
    def retries(self) -> int:
        return max(0, len(self.attempts) - 1)

    @property
    def http_status(self) -> int | None:
        return self.attempts[-1].status if self.attempts else None

    @property
    def server_timing(self) -> str | None:
        return next((a.server_timing for a in reversed(self.attempts) if a.server_timing), None)


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``schema`` with ``additionalProperties: false`` on every object (strict mode)."""
    out = copy.deepcopy(schema)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
                props = node.get("properties", {})
                missing = set(props) - set(node.get("required", []))
                if missing:
                    raise ValueError(f"strict structured output needs every property required: {missing}")
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(out)
    return out


def generation_policy(settings: Settings) -> RetryPolicy:
    return RetryPolicy(
        timeout_s=settings.groq_timeout_s,
        max_attempts=settings.groq_max_attempts,
        initial_delay_s=settings.groq_retry_initial_delay_s,
        max_delay_s=settings.groq_retry_max_delay_s,
        jitter_s=settings.groq_retry_jitter_s,
        rate_limit_max_wait_s=settings.groq_rate_limit_max_wait_s,
    )


def build_http_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(transport=transport) if transport is not None else httpx.Client()


class GroqClient:
    def __init__(
        self,
        settings: Settings,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if settings.groq_api_key is None:
            raise ProviderError("not_configured", "GROQ_API_KEY is not set (backend/.env)")
        self.model = settings.groq_generation_model
        self.max_completion_tokens = settings.groq_max_completion_tokens
        self.reasoning_effort = settings.groq_reasoning_effort
        self.temperature = settings.groq_temperature
        self.policy = generation_policy(settings)
        self._key = settings.groq_api_key
        self._sleep = sleep
        self._clock = clock
        self._http = http or build_http_client(transport)
        self._cooldown_until = 0.0  # clock time before which a 429 asked us not to call
        self._cooldown_lock = threading.Lock()

    def cooldown_remaining(self) -> float:
        with self._cooldown_lock:
            return max(0.0, self._cooldown_until - self._clock())

    def _start_cooldown(self, seconds: float) -> None:
        with self._cooldown_lock:
            self._cooldown_until = max(self._cooldown_until, self._clock() + seconds)

    def _wait_for_cooldown(self, policy: RetryPolicy, deadline: Deadline | None) -> float | None:
        """Wait out an active cooldown if it fits; otherwise raise without sending a request."""
        wait = self.cooldown_remaining()
        if wait <= 0:
            return None
        fits = wait <= policy.rate_limit_max_wait_s and (
            deadline is None or deadline.remaining() >= wait + MIN_ATTEMPT_S
        )
        if not fits:
            error = ProviderError(
                "rate_limited",
                f"rate limit exceeded: an earlier 429 asked to wait {wait:.1f} s more; no request sent",
                None,
                round(wait, 1),
            )
            error.model_requested = self.model
            self._log("rate_limited_cooldown", [], None)
            raise error
        self._sleep(wait)
        return round(wait, 3)

    def payload(
        self,
        system_instruction: str,
        contents: str,
        response_json_schema: dict[str, Any],
        schema_name: str,
        max_completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        token_cap = self.max_completion_tokens
        if max_completion_tokens is not None:
            if not 256 <= max_completion_tokens <= 65536:
                raise ValueError("max_completion_tokens must be between 256 and 65536")
            # Per-call limits may reduce the configured ceiling, never raise it.
            token_cap = min(token_cap, max_completion_tokens)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": contents},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": strict_schema(response_json_schema),
                },
            },
            "max_completion_tokens": token_cap,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            body["temperature"] = self.temperature
        return body

    def generate_json(
        self,
        *,
        system_instruction: str,
        contents: str,
        response_json_schema: dict[str, Any],
        deadline: Deadline | None = None,
        schema_name: str = "response",
        max_attempts: int | None = None,
        max_completion_tokens: int | None = None,
    ) -> GenerationResult:
        """One structured completion; per-call token and attempt limits can only reduce settings."""
        started = time.perf_counter()
        policy = self.policy
        if max_attempts is not None:
            policy = replace(policy, max_attempts=max(1, min(max_attempts, policy.max_attempts)))
        waited = self._wait_for_cooldown(policy, deadline)
        try:
            result = request_json(
                self._http,
                "POST",
                f"{GROQ_BASE_URL}/chat/completions",
                model=self.model,
                operation="chat.completions",
                policy=policy,
                headers={"Authorization": f"Bearer {self._key.get_secret_value()}"},
                payload=self.payload(
                    system_instruction,
                    contents,
                    response_json_schema,
                    schema_name,
                    max_completion_tokens=max_completion_tokens,
                ),
                deadline=deadline,
                sleep=self._sleep,
                status_kinds=GROQ_STATUS_KINDS,  # type: ignore[arg-type]
                provider="groq",
                initial_wait_s=waited,
            )
        except ProviderError as error:
            if error.kind == "rate_limited" and error.retry_after_s:
                self._start_cooldown(error.retry_after_s)
            self._log(error.kind, error.attempts, None)
            raise
        latency_ms = (time.perf_counter() - started) * 1000
        body = result.body
        choices = body.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = choice.get("message") or {}
        finish_reason = choice.get("finish_reason")
        text = message.get("content") or ""
        if not text.strip():
            kind = "blocked" if finish_reason == "content_filter" else "empty"
            error = ProviderError(kind, f"the model returned no text (finish_reason={finish_reason})")  # type: ignore[arg-type]
            error.attempts = result.attempts
            error.model_requested = self.model
            error.model_used = str(body.get("model") or self.model)
            error.status_code = result.attempts[-1].status
            self._log(kind, result.attempts, latency_ms)
            raise error
        usage = body.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        x_groq = body.get("x_groq") or {}
        generation = GenerationResult(
            text=text,
            model_requested=self.model,
            model_used=str(body.get("model") or self.model),
            model_version=body.get("system_fingerprint"),
            response_id=body.get("id"),
            finish_reason=finish_reason,
            usage=Usage(
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                details.get("reasoning_tokens") if isinstance(details, dict) else None,
            ),
            latency_ms=latency_ms,
            attempts=result.attempts,
            request_id=x_groq.get("id") if isinstance(x_groq, dict) else None,
        )
        self._log("ok", result.attempts, latency_ms)
        return generation

    def _log(self, outcome: str, attempts: list[Attempt], latency_ms: float | None) -> None:
        logger.log(
            logging.INFO if outcome == "ok" else logging.WARNING,
            "groq generation %s",
            outcome,
            extra={
                "event": "groq_generation",
                "outcome": outcome,
                "model_requested": self.model,
                "attempts": len(attempts),
                "http_statuses": [a.status for a in attempts],
                "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
            },
        )


def list_models(settings: Settings, http: httpx.Client | None = None, timeout_s: float = 15.0) -> list[str]:
    """IDs from ``GET /openai/v1/models`` (one request, no retries). Raises ProviderError."""
    if settings.groq_api_key is None:
        raise ProviderError("not_configured", "GROQ_API_KEY is not set (backend/.env)")
    policy = RetryPolicy(timeout_s, 1, 0, 0, 0, 0)
    result = request_json(
        http or build_http_client(),
        "GET",
        f"{GROQ_BASE_URL}/models",
        model=settings.groq_generation_model,
        operation="models.list",
        policy=policy,
        headers={"Authorization": f"Bearer {settings.groq_api_key.get_secret_value()}"},
        status_kinds=GROQ_STATUS_KINDS,  # type: ignore[arg-type]
        provider="groq",
    )
    return [str(m.get("id")) for m in result.body.get("data") or [] if isinstance(m, dict)]
