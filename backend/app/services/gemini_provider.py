"""Gemini structured generation through Google's official ``google-genai`` SDK.

One ``GeminiClient`` serves one model. ``GenerationRouter`` holds the primary model's client and,
optionally, a fallback model's client (separate per-model quota and capacity).

Behaviour (verified live 2026-12-08 against this project's key, see docs/architect-review):

* The SDK's own retry loop is disabled (``HttpRetryOptions(attempts=1)``); this client's bounded
  loop is the only retry layer: ``GEMINI_MAX_ATTEMPTS`` attempts with exponential backoff and
  jitter for timeouts, connection errors, 5xx and per-minute 429s.
* 429 handling reads Google's error details: ``RetryInfo.retryDelay`` (e.g. ``"19s"``) is the wait;
  a ``QuotaFailure`` whose quota id is per-day is ``quota_exhausted`` (never retried: waiting
  cannot help, the router moves to the fallback model) and cools this model down for at least
  ``QUOTA_EXHAUSTED_COOLDOWN_S``. A wait above ``GEMINI_RATE_LIMIT_MAX_WAIT_S`` ends the call at once
  and starts a cooldown on this client. During a cooldown later calls are refused locally with the
  same error kind, without sending doomed requests (the router then goes to the fallback model).
* ``RequestRateLimiter`` paces requests below ``GEMINI_REQUESTS_PER_MINUTE`` before sending.
* ``thinking_level`` caps hidden reasoning tokens. Measured: with no cap, ``gemini-3.5-flash``
  spent 242 of a 256-token budget thinking and returned truncated, non-JSON text; with
  ``MINIMAL`` it returned the JSON. Answers use ``GEMINI_THINKING_LEVEL``; the small rewrite and
  concept-query calls pass ``GEMINI_HELPER_THINKING_LEVEL``. Blank: not sent (model default).
* Provider error text is never echoed or logged; errors become :class:`ProviderError` kinds.
"""

from __future__ import annotations

import logging
import random
import re
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from google import genai
from google.genai import types

from app.core.config import Settings
from app.services.deadline import MIN_ATTEMPT_S, Deadline
from app.services.generation_types import GenerationResult, Usage, strict_schema
from app.services.provider_http import (
    RETRYABLE_KINDS,
    Attempt,
    ProviderError,
    RetryPolicy,
    retry_after_seconds,
)
from app.services.rate_limiter import RequestRateLimiter

logger = logging.getLogger(__name__)
_JITTER = random.SystemRandom()
_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)s\s*$")
# A per-day quota does not come back in seconds (the retryDelay Google sends with it is often
# short), so an exhausted model is left alone for at least this long before it is tried again.
QUOTA_EXHAUSTED_COOLDOWN_S = 900.0


def generation_policy(settings: Settings) -> RetryPolicy:
    return RetryPolicy(
        timeout_s=settings.gemini_timeout_s,
        max_attempts=settings.gemini_max_attempts,
        initial_delay_s=settings.gemini_retry_initial_delay_s,
        max_delay_s=settings.gemini_retry_max_delay_s,
        jitter_s=settings.gemini_retry_jitter_s,
        rate_limit_max_wait_s=settings.gemini_rate_limit_max_wait_s,
    )


def http_options(timeout_s: float) -> types.HttpOptions:
    """Per-request options: the timeout, and no SDK retries (our loop is the only retry layer)."""
    return types.HttpOptions(
        timeout=max(1, round(timeout_s * 1000)),
        retry_options=types.HttpRetryOptions(attempts=1),
    )


def build_sdk_client(settings: Settings) -> Any:
    if settings.gemini_api_key is None:
        raise ProviderError("not_configured", "GEMINI_API_KEY is not set (backend/.env)")
    return genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        http_options=http_options(settings.gemini_timeout_s),
    )


def _quota_details(details: list[Any]) -> tuple[float | None, list[str]]:
    """``RetryInfo.retryDelay`` in seconds and the ``QuotaFailure`` quota ids of a 429 body."""
    retry_delay: float | None = None
    quota_ids: list[str] = []
    for detail in details:
        if not isinstance(detail, dict):
            continue
        kind = str(detail.get("@type", ""))
        if kind.endswith("RetryInfo"):
            match = _DURATION.match(str(detail.get("retryDelay", "")))
            if match:
                retry_delay = float(match.group(1))
        elif kind.endswith("QuotaFailure"):
            for violation in detail.get("violations") or []:
                if isinstance(violation, dict) and violation.get("quotaId"):
                    quota_ids.append(str(violation["quotaId"]))
    return retry_delay, quota_ids


def classify(exc: Exception) -> tuple[ProviderError, dict[str, str] | None]:
    """Map an SDK/transport exception to a safe :class:`ProviderError` (no provider text echoed).

    Returns the error and a safe dict for the attempt log (retry delay, quota ids).
    """
    code = getattr(exc, "code", None)
    status = code if isinstance(code, int) else None
    payload = getattr(exc, "details", None)
    error_body = payload.get("error", {}) if isinstance(payload, dict) else {}
    details = (error_body.get("details") or []) if isinstance(error_body, dict) else []
    retry_delay, quota_ids = _quota_details(details)
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    header_wait = retry_after_seconds(headers) if isinstance(headers, Mapping) else None
    retry_after = retry_delay if retry_delay is not None else header_wait
    safe: dict[str, str] = {}
    if retry_after is not None:
        safe["retry-after"] = str(retry_after)
    if quota_ids:
        safe["quota_ids"] = ",".join(quota_ids)[:200]

    name = type(exc).__name__.lower()
    if isinstance(exc, TimeoutError) or "timeout" in name:
        kind, message = "timeout", "Gemini request timed out"
    elif status == 429:
        per_day = any("perday" in q.lower() for q in quota_ids)
        kind = "quota_exhausted" if per_day else "rate_limited"
        message = "Gemini daily quota is exhausted" if per_day else "Gemini rate limit was exceeded"
    elif status in (408, 504):
        kind, message = "timeout", "Gemini request timed out"
    elif status in (502, 503, 529):
        kind, message = "unavailable", "Gemini is temporarily unavailable"
    elif status is not None and status >= 500:
        kind, message = "server_error", "Gemini service error"
    elif status in (401, 403):
        kind, message = "auth", "Gemini rejected the configured API key"
    elif status == 404:
        kind, message = "model_not_found", "The configured Gemini model is unavailable to this API key"
    elif status is not None and 400 <= status < 500:
        kind, message = "bad_request", "Gemini rejected the request"
    elif any(token in name for token in ("connecterror", "networkerror", "connectionerror")):
        kind, message = "unavailable", "Gemini could not be reached"
    else:
        kind, message = "bad_response", "Gemini call failed"

    error = ProviderError(kind, message, status, retry_after)  # type: ignore[arg-type]
    if quota_ids:
        error.error_code = quota_ids[0][:64]
    return error, safe or None


def _thinking(level: str | None) -> types.ThinkingConfig | None:
    return types.ThinkingConfig(thinking_level=level.upper()) if level else None


class GeminiClient:
    """One Gemini model with bounded retries, pacing, a 429 cooldown and the generation contract."""

    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        limiter: RequestRateLimiter | None = None,
    ) -> None:
        self.model = model or settings.gemini_model
        self.max_output_tokens = settings.gemini_max_output_tokens
        self.thinking_level = settings.gemini_thinking_level
        self.policy = generation_policy(settings)
        self._client = client if client is not None else build_sdk_client(settings)
        self._sleep = sleep
        self._clock = clock
        self.limiter = limiter or RequestRateLimiter(settings.gemini_requests_per_minute, clock)
        self._cooldown_until = 0.0
        self._cooldown_kind = "rate_limited"
        self._cooldown_lock = threading.Lock()

    # ------------------------------------------------------------------ cooldown and pacing
    def cooldown_remaining(self) -> float:
        with self._cooldown_lock:
            return max(0.0, self._cooldown_until - self._clock())

    def _start_cooldown(self, seconds: float, kind: str = "rate_limited") -> None:
        if seconds <= 0:
            return
        with self._cooldown_lock:
            until = self._clock() + seconds
            if until >= self._cooldown_until:
                self._cooldown_kind = kind
            self._cooldown_until = max(self._cooldown_until, until)

    def _cool_down_after(self, error: ProviderError) -> None:
        """Start the cooldown a final 429 calls for (a long per-minute retryDelay, or a daily quota)."""
        if error.kind == "quota_exhausted":
            self._start_cooldown(
                max(error.retry_after_s or 0.0, QUOTA_EXHAUSTED_COOLDOWN_S), "quota_exhausted"
            )
        elif error.kind == "rate_limited" and error.retry_after_s is not None:
            self._start_cooldown(error.retry_after_s)

    def _fail(self, error: ProviderError, attempts: list[Attempt]) -> ProviderError:
        error.attempts = attempts
        error.provider = "gemini"
        error.model_requested = self.model
        return error

    def _max_wait(self, deadline: Deadline | None) -> float:
        cap = self.policy.rate_limit_max_wait_s
        if deadline is not None:
            cap = min(cap, max(0.0, deadline.remaining() - MIN_ATTEMPT_S))
        return cap

    def _wait_before_request(self, deadline: Deadline | None, attempts: list[Attempt]) -> float:
        """Honour the 429 cooldown and the local RPM budget; refuse without a request when either is too long.

        A cooldown refusal keeps the kind that started it (``rate_limited`` or ``quota_exhausted``)."""
        waited = 0.0
        cooldown = self.cooldown_remaining()
        if cooldown > 0:
            if cooldown > self._max_wait(deadline):
                exhausted = self._cooldown_kind == "quota_exhausted"
                raise self._fail(
                    ProviderError(
                        "quota_exhausted" if exhausted else "rate_limited",
                        "Gemini daily quota is exhausted for this model"
                        if exhausted
                        else "Gemini asked us to wait before another request",
                        None,
                        round(cooldown, 1),
                    ),
                    attempts,
                )
            self._sleep(cooldown)
            waited += cooldown
        ok, wait = self.limiter.reserve(self._max_wait(deadline))
        if not ok:
            error = ProviderError(
                "rate_limited",
                "the local Gemini request budget (GEMINI_REQUESTS_PER_MINUTE) is used up",
                None,
                wait,
            )
            error.error_code = "local_rpm_budget"
            raise self._fail(error, attempts)
        if wait > 0:
            self._sleep(wait)
            waited += wait
        return round(waited, 3)

    # ------------------------------------------------------------------ generation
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
        thinking_level: str | None = None,
    ) -> GenerationResult:
        del schema_name  # the Gemini structured-output API takes the schema but no schema name
        started = time.perf_counter()
        attempts: list[Attempt] = []
        token_cap = self.max_output_tokens
        if max_completion_tokens is not None:
            token_cap = min(token_cap, max_completion_tokens)
        attempt_limit = self.policy.max_attempts
        if max_attempts is not None:
            attempt_limit = max(1, min(max_attempts, attempt_limit))
        level = thinking_level if thinking_level is not None else self.thinking_level
        schema = strict_schema(response_json_schema)
        backoff_wait = 0.0

        for index in range(attempt_limit):
            remaining = deadline.remaining() if deadline is not None else self.policy.timeout_s
            if deadline is not None and remaining < MIN_ATTEMPT_S:
                raise self._fail(
                    ProviderError("deadline_exceeded", "request deadline is too close for Gemini generation"),
                    attempts,
                )
            if deadline is not None and deadline.requests.exhausted():
                # Only reachable before the first attempt: a retry is not started without budget.
                error = ProviderError(
                    "request_budget_exhausted",
                    "this turn has used its Gemini generation requests (TUTOR_MAX_GENERATION_REQUESTS)",
                )
                error.error_code = "turn_request_budget"
                raise self._fail(error, attempts)
            waited = backoff_wait + self._wait_before_request(deadline, attempts)
            if deadline is not None:
                deadline.requests.take()  # booked after the waits: a local refusal costs nothing
            remaining = deadline.remaining() if deadline is not None else self.policy.timeout_s
            timeout_s = min(self.policy.timeout_s, remaining)
            call_started = time.perf_counter()
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_json_schema=schema,
                        max_output_tokens=token_cap,
                        thinking_config=_thinking(level),
                        http_options=http_options(timeout_s),
                    ),
                )
            except Exception as exc:
                error, safe = classify(exc)
                attempts.append(
                    Attempt(
                        model=self.model,
                        method="models.generate_content",
                        status=error.status_code,
                        latency_ms=round((time.perf_counter() - call_started) * 1000, 1),
                        error=type(exc).__name__,
                        rate_limit=safe,
                        waited_s=waited or None,
                    )
                )
                retry_after = error.retry_after_s
                no_budget = deadline is not None and deadline.requests.exhausted()
                if error.kind not in RETRYABLE_KINDS or index + 1 >= attempt_limit or no_budget:
                    self._cool_down_after(error)
                    self._log(error.kind, attempts, time.perf_counter() - started)
                    raise self._fail(error, attempts) from exc
                backoff = min(
                    self.policy.max_delay_s, self.policy.initial_delay_s * (2**index)
                ) + _JITTER.uniform(0, self.policy.jitter_s)
                wait = max(backoff, retry_after or 0.0)
                if wait > self.policy.rate_limit_max_wait_s or (
                    deadline is not None and deadline.remaining() < wait + MIN_ATTEMPT_S
                ):
                    self._cool_down_after(error)
                    self._log(error.kind, attempts, time.perf_counter() - started)
                    raise self._fail(error, attempts) from exc
                self._sleep(wait)
                backoff_wait = round(wait, 3)
                continue

            candidates = getattr(response, "candidates", None) or []
            candidate = candidates[0] if candidates else None
            finish_value = getattr(candidate, "finish_reason", None)
            finish_reason = getattr(finish_value, "name", None) or (
                str(finish_value) if finish_value is not None else None
            )
            attempts.append(
                Attempt(
                    model=self.model,
                    method="models.generate_content",
                    status=200,
                    latency_ms=round((time.perf_counter() - call_started) * 1000, 1),
                    waited_s=waited or None,
                )
            )
            text = getattr(response, "text", None)
            if not isinstance(text, str) or not text.strip():
                blocked = any(word in (finish_reason or "").upper() for word in ("SAFETY", "BLOCK"))
                self._log("blocked" if blocked else "empty", attempts, time.perf_counter() - started)
                raise self._fail(
                    ProviderError("blocked" if blocked else "empty", "Gemini returned no answer text"),
                    attempts,
                )

            metadata = getattr(response, "usage_metadata", None)
            sdk_http_response = getattr(response, "sdk_http_response", None)
            response_headers = getattr(sdk_http_response, "headers", None)
            request_id = None
            if isinstance(response_headers, Mapping):
                request_id = response_headers.get("x-goog-request-id") or response_headers.get("x-request-id")
            self._log("ok", attempts, time.perf_counter() - started)
            # JSON parsing, schema validation and the one repair stay in TutorService.
            return GenerationResult(
                text=text,
                model_requested=self.model,
                model_used=str(getattr(response, "model_version", None) or self.model),
                model_version=getattr(response, "model_version", None),
                response_id=getattr(response, "response_id", None),
                finish_reason=finish_reason,
                usage=Usage(
                    getattr(metadata, "prompt_token_count", None),
                    getattr(metadata, "candidates_token_count", None),
                    getattr(metadata, "thoughts_token_count", None),
                ),
                latency_ms=(time.perf_counter() - started) * 1000,
                attempts=attempts,
                request_id=request_id,
                provider="gemini",
            )

        raise AssertionError("bounded Gemini retry loop ended without a result or error")

    def _log(self, outcome: str, attempts: list[Attempt], elapsed_s: float) -> None:
        logger.log(
            logging.INFO if outcome == "ok" else logging.WARNING,
            "gemini generation %s",
            outcome,
            extra={
                "event": "gemini_generation",
                "outcome": outcome,
                "model_requested": self.model,
                "attempts": len(attempts),
                "statuses": [attempt.status for attempt in attempts],
                "latency_ms": round(elapsed_s * 1000, 1),
            },
        )


def list_models(settings: Settings, client: Any | None = None) -> list[tuple[str, list[str]]]:
    """Model IDs and supported actions available to the configured key (one request, no retries)."""
    sdk = client if client is not None else build_sdk_client(settings)
    try:
        result: list[tuple[str, list[str]]] = []
        for model in sdk.models.list():
            name = getattr(model, "name", None)
            if name:
                actions = [str(a) for a in (getattr(model, "supported_actions", None) or [])]
                result.append((str(name).removeprefix("models/"), actions))
        return result
    except ProviderError:
        raise
    except Exception as exc:
        error, _ = classify(exc)
        error.provider = "gemini"
        raise error from exc
