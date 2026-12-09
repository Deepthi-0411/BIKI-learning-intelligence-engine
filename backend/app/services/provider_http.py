"""Shared provider error model, per-attempt diagnostics and retry policy.

Used by the Gemini generation client (``gemini_provider``) and the Gemini embedder. Errors are
classified into a small set of kinds so the API can tell the student (and the diagnostics panel)
what happened without echoing provider text:

* **Retried** (within a bounded loop, backoff with jitter, deadline-aware): ``timeout``,
  ``unavailable`` (502/503/connection), ``server_error`` (other 5xx), ``rate_limited`` (per-minute 429
  with a short retry delay).
* **Never retried:** ``quota_exhausted`` (per-day quota), ``auth``, ``model_not_found``,
  ``bad_request``, ``blocked``, ``empty``, ``bad_response``.
* **Local refusals** (no request sent): ``not_configured``, ``deadline_exceeded``,
  ``request_budget_exhausted`` (the turn's ``TUTOR_MAX_GENERATION_REQUESTS``), ``circuit_open``
  and a ``rate_limited`` raised by the cooldown or the request budget (``attempts`` empty).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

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
    "request_budget_exhausted",
    "circuit_open",
    "bad_response",
]
RETRYABLE_KINDS: frozenset[str] = frozenset({"timeout", "unavailable", "server_error", "rate_limited"})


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
        # Filled in by the clients and the router: what was actually sent before giving up.
        self.attempts: list[Attempt] = []
        self.provider: str | None = None
        self.model_requested: str | None = None
        self.model_used: str | None = None
        self.provider_fallback_reason: str | None = None
        self.primary_error_kind: str | None = None
        # A safe identifier of the error (e.g. the Gemini quota id, or "local_rpm_budget").
        self.error_code: str | None = None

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
    error: str | None = None  # exception class when the attempt failed
    rate_limit: dict[str, str] | None = None  # safe 429 details: retry-after, quota ids
    error_body: dict[str, Any] | None = None
    waited_s: float | None = None  # backoff / retry delay / cooldown / pacing wait before this attempt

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


def retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(str(value).strip())
    except ValueError:  # an HTTP-date is not used by the Gemini API
        return None
    return seconds if seconds >= 0 else None
