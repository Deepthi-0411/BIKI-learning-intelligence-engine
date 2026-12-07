"""Gemini text generation with JSON output, bounded retries and measured per-attempt details.

Verified behaviour (google-genai 3.7, 2026-12-07):

* Structured output: ``response_mime_type="application/json"`` + ``response_json_schema``.
* ``HttpOptions.timeout`` (ms) is also sent to the server as ``X-Server-Timeout``; the server
  rejects deadlines under 10 s with a 400. A slow call ends as ``httpx.TimeoutException``
  (client side) or ``504 DEADLINE_EXCEEDED`` (server side).
* Under load the API answers ``503 UNAVAILABLE`` ("high demand"). It happened on every
  gemini-3.8-flash request that day and on some gemini-3.5-flash-lite requests.
* The SDK retries with tenacity according to ``HttpRetryOptions``: listed HTTP codes, plus
  httpx timeouts and connection errors, with ``min(max_delay, initial * exp_base^n) + jitter``.

Retry policy (one logical call):

* 502 / 503 / 504 and transport errors: retried by the SDK, ``GEMINI_MAX_ATTEMPTS`` attempts in
  total, exponential backoff with jitter.
* 429: not retried by the SDK. The error's ``RetryInfo`` and ``QuotaFailure`` details decide:
  a daily quota fails at once (``quota_exhausted``); a short ``retryDelay`` (at most
  ``GEMINI_RATE_LIMIT_MAX_WAIT_S``) is waited once; anything else fails (``rate_limited``)
  with the retry-after time.
* Never retried: 400 (malformed request), 401/403 and invalid API keys (``auth``), 404 unknown
  model (``model_not_found``), 500, blocked or empty output.
* Optional ``GEMINI_FALLBACK_MODEL``: tried once (with the same policy) only after a
  ``timeout``/``unavailable`` failure of the primary model. Off by default.
* Optional request :class:`Deadline`: each call's per-attempt timeout and number of attempts are
  cut so that their worst case (attempts x timeout + waits) fits in the time left; with less
  than 10 s left no request is sent (``deadline_exceeded``). Applied per request through
  ``GenerateContentConfig.http_options``, which keeps the traced httpx client (verified).

Every HTTP attempt passes through a traced httpx client (see ``http_trace``), so the result
reports the model ID actually sent, the number of attempts, each status and ``Server-Timing``.
Failures surface as :class:`ProviderError`; nothing here fabricates an answer.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from app.core.config import Settings
from app.services.deadline import SERVER_MIN_TIMEOUT_S, Deadline
from app.services.http_trace import Attempt, traced_httpx_client, tracing

logger = logging.getLogger(__name__)

ProviderErrorKind = Literal[
    "timeout",
    "unavailable",
    "server_error",
    "rate_limited",
    "quota_exhausted",
    "auth",
    "model_not_found",
    "bad_request",
    "blocked",
    "empty",
    "not_configured",
    "deadline_exceeded",
    # Embedding-only categories, carried into tutor diagnostics:
    "circuit_open",
    "bad_response",
]
RETRYABLE_STATUS_CODES = (502, 503, 504)
FALLBACK_KINDS: frozenset[str] = frozenset({"timeout", "unavailable"})
STARTUP_CHECK_TIMEOUT_MS = 15_000
_DURATION = re.compile(r"^\s*([0-9]*\.?[0-9]+)s\s*$")


class ProviderError(Exception):
    def __init__(
        self,
        kind: ProviderErrorKind,
        message: str,
        status_code: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        # Filled in by GeminiClient: what was actually sent before giving up.
        self.attempts: list[Attempt] = []
        self.model_requested: str | None = None
        self.model_used: str | None = None

    @property
    def retries(self) -> int:
        return max(0, len(self.attempts) - 1)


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
    model_requested: str
    model_used: str  # the model ID in the request URL of the successful attempt
    model_version: str | None  # as reported in the response body
    response_id: str | None
    finish_reason: str | None
    usage: Usage
    latency_ms: float
    attempts: list[Attempt]
    fallback_used: bool = False

    @property
    def retries(self) -> int:
        return max(0, len(self.attempts) - 1)

    @property
    def http_status(self) -> int | None:
        return self.attempts[-1].status if self.attempts else None

    @property
    def server_timing(self) -> str | None:
        return next((a.server_timing for a in reversed(self.attempts) if a.server_timing), None)


@dataclass
class ModelCheck:
    model_id: str
    role: str
    ok: bool
    resolved_name: str | None = None
    supported_actions: list[str] = field(default_factory=list)
    error: str | None = None


# ----------------------------------------------------------------------------- classification


def _error_body(exc: BaseException) -> dict[str, Any]:
    details = getattr(exc, "details", None)
    if isinstance(details, list) and len(details) == 1:
        details = details[0]
    if not isinstance(details, dict):
        return {}
    inner = details.get("error")
    return inner if isinstance(inner, dict) else details


def _detail_items(exc: BaseException) -> list[dict[str, Any]]:
    items = _error_body(exc).get("details")
    return [d for d in items if isinstance(d, dict)] if isinstance(items, list) else []


def rate_limit_info(exc: BaseException) -> tuple[float | None, list[str]]:
    """(retry delay in seconds from RetryInfo, quota IDs from QuotaFailure) of a 429 error."""
    delay: float | None = None
    quota_ids: list[str] = []
    for d in _detail_items(exc):
        kind = str(d.get("@type", ""))
        if kind.endswith("google.rpc.RetryInfo"):
            m = _DURATION.match(str(d.get("retryDelay", "")))
            delay = float(m.group(1)) if m else None
        elif kind.endswith("google.rpc.QuotaFailure"):
            quota_ids += [str(v.get("quotaId", "")) for v in d.get("violations", []) if isinstance(v, dict)]
    return delay, quota_ids


def _is_invalid_key(exc: BaseException) -> bool:
    reasons = {str(d.get("reason", "")) for d in _detail_items(exc)}
    message = str(_error_body(exc).get("message", ""))
    return "API_KEY_INVALID" in reasons or "API key not valid" in message


def classify(exc: BaseException) -> ProviderError:
    """Map an SDK/transport exception to a ProviderError. Messages never contain request data."""
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, httpx.TimeoutException):
        return ProviderError("timeout", "the model did not respond within the timeout")
    if isinstance(exc, httpx.TransportError):
        return ProviderError("unavailable", f"network error: {type(exc).__name__}")
    code = getattr(exc, "code", None)
    if not isinstance(code, int):
        return ProviderError("unavailable", f"unexpected provider error: {type(exc).__name__}")
    status = str(_error_body(exc).get("status", "")) or None
    if code in (408, 504):
        return ProviderError("timeout", "the model did not respond within the timeout", code)
    if code in (502, 503):
        return ProviderError("unavailable", f"the model is unavailable or overloaded ({code} {status})", code)
    if code >= 500:
        return ProviderError("server_error", f"the model service failed ({code} {status})", code)
    if code == 429:
        delay, quota_ids = rate_limit_info(exc)
        if any("PerDay" in q for q in quota_ids):
            return ProviderError("quota_exhausted", "the daily request quota is used up", code, delay)
        return ProviderError("rate_limited", "rate limit exceeded", code, delay)
    if code in (401, 403) or (code == 400 and _is_invalid_key(exc)):
        return ProviderError("auth", f"the API key was rejected ({code} {status})", code)
    if code == 404:
        return ProviderError("model_not_found", f"the model ID is not available ({code} {status})", code)
    return ProviderError("bad_request", f"the request was rejected ({code} {status})", code)


def _usage(response: Any) -> Usage:
    u = getattr(response, "usage_metadata", None)
    if u is None:
        return Usage()
    return Usage(
        getattr(u, "prompt_token_count", None),
        getattr(u, "candidates_token_count", None),
        getattr(u, "thoughts_token_count", None),
    )


# ----------------------------------------------------------------------------- client


def retry_options(settings: Settings, attempts: int | None = None) -> Any:
    from google.genai import types

    return types.HttpRetryOptions(
        attempts=attempts if attempts is not None else settings.gemini_max_attempts,
        initial_delay=settings.gemini_retry_initial_delay_s,
        max_delay=settings.gemini_retry_max_delay_s,
        exp_base=2,
        jitter=settings.gemini_retry_jitter_s,
        http_status_codes=list(RETRYABLE_STATUS_CODES),
    )


def build_sdk_client(settings: Settings, transport: httpx.BaseTransport | None = None) -> Any:
    """A google-genai client whose retries follow the settings and whose HTTP attempts are traced."""
    from google import genai
    from google.genai import types

    if settings.gemini_api_key is None:
        raise ProviderError("not_configured", "GEMINI_API_KEY is not set (backend/.env)")
    return genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        http_options=types.HttpOptions(
            timeout=settings.gemini_timeout_s * 1000,
            retry_options=retry_options(settings),
            httpx_client=traced_httpx_client(transport=transport) if transport else traced_httpx_client(),
        ),
    )


class GeminiClient:
    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = settings.gemini_model
        self.fallback_model = (
            settings.gemini_fallback_model
            if settings.gemini_fallback_model != settings.gemini_model
            else None
        )
        self.max_output_tokens = settings.gemini_max_output_tokens
        self.rate_limit_max_wait_s = settings.gemini_rate_limit_max_wait_s
        self._settings = settings
        self._sleep = sleep
        self._client = client if client is not None else build_sdk_client(settings, transport)

    def generate_json(
        self,
        *,
        system_instruction: str,
        contents: str,
        response_json_schema: dict[str, Any],
        deadline: Deadline | None = None,
    ) -> GenerationResult:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_json_schema=response_json_schema,
            max_output_tokens=self.max_output_tokens,
        )
        started = time.perf_counter()
        with tracing() as trace:
            try:
                response, used = self._call(self.model, contents, config, deadline), self.model
            except ProviderError as primary_error:
                if self.fallback_model is None or primary_error.kind not in FALLBACK_KINDS:
                    raise self._fail(primary_error, trace.attempts, self.model) from primary_error
                logger.warning(
                    "primary model failed, trying the configured fallback model",
                    extra={
                        "event": "gemini_fallback",
                        "model_requested": self.model,
                        "fallback_model": self.fallback_model,
                        "kind": primary_error.kind,
                    },
                )
                try:
                    response = self._call(self.fallback_model, contents, config, deadline)
                    used = self.fallback_model
                except ProviderError as fallback_error:
                    raise self._fail(fallback_error, trace.attempts, self.fallback_model) from fallback_error
            attempts = list(trace.attempts)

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
            raise self._fail(error, attempts, used)
        result = GenerationResult(
            text=text,
            model_requested=self.model,
            model_used=next((a.model for a in reversed(attempts) if a.model), used),
            model_version=getattr(response, "model_version", None),
            response_id=getattr(response, "response_id", None),
            finish_reason=finish_reason,
            usage=_usage(response),
            latency_ms=latency_ms,
            attempts=attempts,
            fallback_used=used != self.model,
        )
        self._log(result.model_used, "ok", attempts, latency_ms)
        return result

    def _budgeted(self, config: Any, deadline: Deadline | None) -> Any:
        """``config`` with a per-request timeout and attempt count that fit the deadline."""
        if deadline is None:
            return config
        from google.genai import types

        s = self._settings
        plan = deadline.plan(
            s.gemini_timeout_s, s.gemini_max_attempts, s.gemini_retry_max_delay_s + s.gemini_retry_jitter_s
        )
        if plan is None:
            raise ProviderError(
                "deadline_exceeded", "the request deadline left too little time for a generation attempt"
            )
        options = types.HttpOptions(
            timeout=int(plan.timeout_s * 1000), retry_options=retry_options(s, plan.attempts)
        )
        return config.model_copy(update={"http_options": options})

    def _call(self, model: str, contents: str, config: Any, deadline: Deadline | None = None) -> Any:
        """One SDK call (with the SDK's own retries), plus at most one wait-and-retry on a 429."""
        try:
            return self._client.models.generate_content(
                model=model, contents=contents, config=self._budgeted(config, deadline)
            )
        except ProviderError:
            raise
        except Exception as exc:
            error = classify(exc)
            wait = error.retry_after_s
            if error.kind != "rate_limited" or wait is None or wait > self.rate_limit_max_wait_s:
                raise error from exc
            if deadline is not None and deadline.remaining() < wait + SERVER_MIN_TIMEOUT_S:
                raise error from exc
            logger.warning(
                "rate limited, waiting once as the API asked",
                extra={"event": "gemini_rate_limit_wait", "model": model, "wait_s": wait},
            )
            self._sleep(wait)
        try:
            return self._client.models.generate_content(
                model=model, contents=contents, config=self._budgeted(config, deadline)
            )
        except ProviderError:
            raise
        except Exception as exc:
            raise classify(exc) from exc

    def _fail(self, error: ProviderError, attempts: list[Attempt], model_used: str) -> ProviderError:
        error.attempts = list(attempts)
        error.model_requested = self.model
        error.model_used = next((a.model for a in reversed(attempts) if a.model), model_used)
        if error.status_code is None and attempts and attempts[-1].status:
            error.status_code = attempts[-1].status
        self._log(error.model_used, error.kind, error.attempts, None)
        return error

    def _log(
        self, model_used: str | None, outcome: str, attempts: list[Attempt], latency_ms: float | None
    ) -> None:
        logger.log(
            logging.INFO if outcome == "ok" else logging.WARNING,
            "gemini generation %s",
            outcome,
            extra={
                "event": "gemini_generation",
                "outcome": outcome,
                "model_requested": self.model,
                "model_used": model_used,
                "attempts": len(attempts),
                "http_statuses": [a.status for a in attempts],
                "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
            },
        )


# ----------------------------------------------------------------------------- startup check


def check_models(settings: Settings, client: Any | None = None) -> list[ModelCheck]:
    """``models.get`` for the generation, embedding and (if set) candidate models. Never raises."""
    roles = [("generation", settings.gemini_model), ("embedding", settings.gemini_embedding_model)]
    if settings.gemini_candidate_model:
        roles.append(("candidate", settings.gemini_candidate_model))
    if client is None:
        if settings.gemini_api_key is None:
            return [ModelCheck(m, role, False, error="GEMINI_API_KEY is not set") for role, m in roles]
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(),
            http_options=types.HttpOptions(
                timeout=STARTUP_CHECK_TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1)
            ),
        )
    required = {"generation": "generateContent", "candidate": "generateContent", "embedding": "embedContent"}
    results: list[ModelCheck] = []
    for role, model_id in roles:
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
