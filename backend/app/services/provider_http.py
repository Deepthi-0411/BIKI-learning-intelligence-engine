"""JSON-over-HTTP calls to the model providers (Groq generation, Cohere embeddings).

Both providers are called through their documented REST endpoints with one ``httpx.Client``, and
this module is the only retry layer (the SDKs' own retry loops are not used), so every call has
the same guarantees:

* **Bounded attempts.** At most ``RetryPolicy.max_attempts`` HTTP requests per logical call.
* **Retried:** timeouts, connection errors, 408, 429 (see below), 5xx, and provider-specific
  "temporarily unavailable" codes (Groq 498: flex tier at capacity).
* **Never retried:** 400 / 413 / 422 (malformed request), 401 / 403 / Cohere 498 (``auth``),
  404 (``model_not_found``) and any other 4xx.
* **429:** the wait is ``max(backoff, retry-after)``. A ``retry-after`` header longer than
  ``rate_limit_max_wait_s`` ends the call at once (``rate_limited``, with the time to wait).
  Groq documents ``retry-after`` in seconds on 429; Cohere documents no such header, so its
  429s use the backoff.
* **Request deadline:** each attempt's timeout is cut to the time left; no attempt starts with
  less than ``MIN_ATTEMPT_S`` left (``deadline_exceeded``), and no wait starts that would leave
  less than that.
* **Measured diagnostics:** one :class:`Attempt` per HTTP request (model, status, latency, the
  wait before it, the error class when no response came, for 429 the documented rate-limit
  headers, and for any error status a *safe* summary of the error body: ``type``, ``code``,
  ``param``, the message cut to 300 characters with anything key-like redacted, and the length of
  Groq's ``failed_generation``). No request bodies, no model output and no headers that could
  carry the API key are recorded. Groq's ``failed_generation`` (the model output that failed
  structured-output validation) is kept on the :class:`ProviderError` in memory only, for the
  one controlled repair the tutor may make; it is never logged or stored.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import httpx

from app.services.deadline import MIN_ATTEMPT_S, Deadline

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
    "circuit_open",
    "bad_response",
]
RETRYABLE_KINDS: frozenset[str] = frozenset({"timeout", "unavailable", "server_error", "rate_limited"})
# Documented rate-limit headers (Groq); recorded on a 429 so the limit that was hit is known.
RATE_LIMIT_HEADERS = (
    "retry-after",
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
)


# Error-body fields that identify the error without echoing the request.
SAFE_ERROR_FIELDS = ("type", "code", "param")
ERROR_MESSAGE_MAX_CHARS = 300
# Bearer tokens and provider key formats (Groq gsk_, OpenAI-style sk-, long hex/base64 runs), and
# account identifiers: Groq's 429 message names the organisation ("in organization `org_...`").
_SECRET = re.compile(r"(?i)(bearer\s+|gsk_|sk-|org_)[A-Za-z0-9._\-]{6,}|[A-Za-z0-9+/_\-]{40,}")


def redact(text: str) -> str:
    return _SECRET.sub("[redacted]", text)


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
        # Filled in by the clients: what was actually sent before giving up.
        self.attempts: list[Attempt] = []
        self.model_requested: str | None = None
        self.model_used: str | None = None
        # From the error body of the last response (safe fields only; see SAFE_ERROR_FIELDS).
        self.error_code: str | None = None
        self.error_type: str | None = None
        self.error_message: str | None = None  # redacted and truncated
        # Groq structured-output failures: the rejected model output. In memory only.
        self.failed_generation: str | None = None

    @property
    def retries(self) -> int:
        return max(0, len(self.attempts) - 1)


@dataclass
class Attempt:
    model: str | None
    method: str | None
    status: int | None = None
    latency_ms: float | None = None
    server_timing: str | None = None
    error: str | None = None  # transport error class when no response arrived
    rate_limit: dict[str, str] | None = None  # documented rate-limit headers of the response
    error_body: dict[str, Any] | None = None  # safe summary of an error response body
    waited_s: float | None = None  # backoff / retry-after / cooldown wait before this attempt

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetryPolicy:
    timeout_s: float
    max_attempts: int
    initial_delay_s: float
    max_delay_s: float
    jitter_s: float
    rate_limit_max_wait_s: float


@dataclass
class HttpResult:
    body: dict[str, Any]
    attempts: list[Attempt] = field(default_factory=list)


def retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:  # an HTTP-date is not documented by either provider
        return None
    return seconds if seconds >= 0 else None


def classify_status(code: int, overrides: Mapping[int, ProviderErrorKind] | None = None) -> ProviderErrorKind:
    if overrides and code in overrides:
        return overrides[code]
    if code in (408, 504):
        return "timeout"
    if code in (502, 503):
        return "unavailable"
    if code >= 500:
        return "server_error"
    if code == 429:
        return "rate_limited"
    if code in (401, 403):
        return "auth"
    if code == 404:
        return "model_not_found"
    return "bad_request"


MESSAGES: dict[str, str] = {
    "timeout": "the provider did not respond within the timeout",
    "unavailable": "the provider is unavailable or overloaded",
    "server_error": "the provider failed",
    "rate_limited": "rate limit exceeded",
    "auth": "the API key was rejected",
    "model_not_found": "the model ID is not available",
    "bad_request": "the request was rejected",
}


def error_details(response: httpx.Response) -> tuple[dict[str, Any] | None, str | None]:
    """A safe summary of an error body, and Groq's ``failed_generation`` (in memory only).

    Groq (OpenAI-style): ``{"error": {"message", "type", "code", "param", "failed_generation"}}``.
    Cohere: ``{"id", "message"}``. Only ``type``, ``code``, ``param``, a redacted message cut to
    ``ERROR_MESSAGE_MAX_CHARS`` and the length of the failed generation are kept.
    """
    try:
        body = response.json()
    except ValueError:
        return ({"body": "not JSON", "content_type": response.headers.get("content-type", "")[:64]}, None)
    if not isinstance(body, dict):
        return None, None
    error = body.get("error") if isinstance(body.get("error"), dict) else body
    safe: dict[str, Any] = {k: str(error[k])[:64] for k in SAFE_ERROR_FIELDS if error.get(k)}
    message = error.get("message")
    if isinstance(message, str) and message.strip():
        safe["message"] = redact(message.strip())[:ERROR_MESSAGE_MAX_CHARS]
    failed = error.get("failed_generation")
    if isinstance(failed, str):
        safe["failed_generation_chars"] = len(failed)
    return (safe or None), (failed if isinstance(failed, str) and failed.strip() else None)


def request_json(
    http: httpx.Client,
    method: str,
    url: str,
    *,
    model: str,
    operation: str,
    policy: RetryPolicy,
    headers: Mapping[str, str],
    payload: dict[str, Any] | None = None,
    deadline: Deadline | None = None,
    sleep: Callable[[float], None] = time.sleep,
    status_kinds: Mapping[int, ProviderErrorKind] | None = None,
    provider: str = "provider",
    initial_wait_s: float | None = None,
) -> HttpResult:
    """One logical call with bounded retries. Raises :class:`ProviderError` with ``attempts``."""
    attempts: list[Attempt] = []
    waited: float | None = initial_wait_s

    def fail(error: ProviderError) -> ProviderError:
        error.attempts = list(attempts)
        error.model_requested = model
        error.model_used = model if attempts else None
        if error.status_code is None and attempts and attempts[-1].status:
            error.status_code = attempts[-1].status
        return error

    while True:
        timeout = float(policy.timeout_s)
        if deadline is not None:
            if deadline.remaining() < MIN_ATTEMPT_S:
                raise fail(
                    ProviderError(
                        "deadline_exceeded",
                        f"the request deadline left too little time for a {operation} attempt",
                    )
                )
            timeout = min(timeout, deadline.remaining())
        attempt = Attempt(model=model, method=operation, waited_s=waited)
        attempts.append(attempt)
        waited = None
        started = time.perf_counter()
        error: ProviderError
        try:
            response = http.request(method, url, headers=dict(headers), json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            attempt.error = type(exc).__name__
            error = ProviderError("timeout", MESSAGES["timeout"])
        except httpx.TransportError as exc:
            attempt.error = type(exc).__name__
            error = ProviderError("unavailable", f"network error: {type(exc).__name__}")
        else:
            attempt.status = response.status_code
            attempt.latency_ms = round((time.perf_counter() - started) * 1000, 1)
            attempt.server_timing = response.headers.get("server-timing")
            # The documented rate-limit headers, on every response (a success shows how close the
            # next call is to the limit; a 429 shows which limit was hit).
            attempt.rate_limit = {
                h: response.headers[h] for h in RATE_LIMIT_HEADERS if h in response.headers
            } or None
            if response.is_success:
                try:
                    body = response.json()
                except ValueError as exc:
                    raise fail(ProviderError("bad_response", f"{provider} returned non-JSON")) from exc
                if not isinstance(body, dict):
                    raise fail(ProviderError("bad_response", f"{provider} returned an unexpected body"))
                return HttpResult(body, attempts)
            code = response.status_code
            kind = classify_status(code, status_kinds)
            retry_after = retry_after_seconds(response.headers) if kind == "rate_limited" else None
            safe, failed_generation = error_details(response)
            attempt.error_body = safe
            safe = safe or {}
            detail = safe.get("code") or safe.get("type")  # the most specific identifier
            error = ProviderError(
                kind,
                f"{MESSAGES.get(kind, kind)} ({code}{', ' + detail if detail else ''})",
                code,
                retry_after,
            )
            error.error_code, error.error_type = safe.get("code"), safe.get("type")
            error.error_message, error.failed_generation = safe.get("message"), failed_generation

        n = len(attempts)
        retryable = error.kind in RETRYABLE_KINDS and not (
            error.kind == "rate_limited"
            and error.retry_after_s is not None
            and error.retry_after_s > policy.rate_limit_max_wait_s
        )
        delay = min(policy.max_delay_s, policy.initial_delay_s * 2 ** (n - 1))
        # Jitter only spreads retries out; it is not a security value.
        delay += random.uniform(0, policy.jitter_s) if policy.jitter_s > 0 else 0.0  # noqa: S311
        delay = max(delay, error.retry_after_s or 0.0)
        out_of_time = deadline is not None and deadline.remaining() < delay + MIN_ATTEMPT_S
        if not retryable or n >= policy.max_attempts or out_of_time:
            if retryable and out_of_time and n < policy.max_attempts:
                error.args = (f"{error.args[0]} (retries stopped by the request deadline)",)
            raise fail(error)
        pending_wait = round(delay, 3)
        logger.warning(
            "%s %s failed, retrying",
            provider,
            operation,
            extra={
                "event": f"{provider}_retry",
                "operation": operation,
                "status": error.status_code,
                "kind": error.kind,
                "attempt": n,
                "delay_s": round(delay, 2),
            },
        )
        sleep(delay)
        waited = pending_wait
