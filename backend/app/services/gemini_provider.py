"""Gemini structured generation using Google's official google-genai SDK."""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from google import genai
from google.genai import types

from app.core.config import Settings
from app.services.deadline import MIN_ATTEMPT_S, Deadline
from app.services.groq_client import GenerationResult, Usage, strict_schema
from app.services.provider_http import (
    RETRYABLE_KINDS,
    Attempt,
    ProviderError,
    RetryPolicy,
    retry_after_seconds,
)

logger = logging.getLogger(__name__)
_JITTER = random.SystemRandom()


def generation_policy(settings: Settings) -> RetryPolicy:
    return RetryPolicy(
        timeout_s=settings.gemini_timeout_s,
        max_attempts=settings.gemini_max_attempts,
        initial_delay_s=settings.gemini_retry_initial_delay_s,
        max_delay_s=settings.gemini_retry_max_delay_s,
        jitter_s=settings.gemini_retry_jitter_s,
        rate_limit_max_wait_s=settings.gemini_rate_limit_max_wait_s,
    )


def _http_options(timeout_s: float) -> types.HttpOptions:
    # Disable SDK retries: GeminiClient owns the single bounded retry loop.
    return types.HttpOptions(
        timeout=max(1, round(timeout_s * 1000)),
        retry_options=types.HttpRetryOptions(attempts=1),
    )


def _error_from_exception(exc: Exception) -> tuple[ProviderError, dict[str, str] | None]:
    """Convert SDK/transport exceptions to safe errors; provider text is never echoed or logged."""
    code = getattr(exc, "code", None)
    status = code if isinstance(code, int) else None
    payload = getattr(exc, "details", None)
    error_body = payload.get("error", {}) if isinstance(payload, dict) else {}
    error_status = error_body.get("status") if isinstance(error_body, dict) else None
    error_message = error_body.get("message", "") if isinstance(error_body, dict) else ""
    details = (error_body.get("details") or []) if isinstance(error_body, dict) else []
    quota_error = (
        error_status == "RESOURCE_EXHAUSTED"
        and (
            "quota" in str(error_message).lower()
            or any(
                "QuotaFailure" in str(detail.get("@type", ""))
                for detail in details
                if isinstance(detail, dict)
            )
        )
    )
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    retry_after = retry_after_seconds(headers) if isinstance(headers, Mapping) else None
    safe_headers = {"retry-after": str(retry_after)} if retry_after is not None else None

    name = type(exc).__name__.lower()
    if isinstance(exc, TimeoutError) or "timeout" in name:
        kind = "timeout"
        message = "Gemini request timed out"
    elif status == 429:
        kind = "quota_exhausted" if quota_error else "rate_limited"
        message = "Gemini quota is exhausted" if quota_error else "Gemini rate limit was exceeded"
    elif status in (408, 504):
        kind = "timeout"
        message = "Gemini request timed out"
    elif status in (502, 503, 529):
        kind = "unavailable"
        message = "Gemini is temporarily unavailable"
    elif status is not None and status >= 500:
        kind = "server_error"
        message = "Gemini service error"
    elif status in (401, 403):
        kind = "auth"
        message = "Gemini rejected the configured API key"
    elif status == 404:
        kind = "model_not_found"
        message = "The configured Gemini model is unavailable to this API key"
    elif status is not None and 400 <= status < 500:
        kind = "bad_request"
        message = "Gemini rejected the generation request"
    elif any(token in name for token in ("connecterror", "networkerror", "connectionerror")):
        kind = "unavailable"
        message = "Gemini could not be reached"
    else:
        kind = "bad_response"
        message = "Gemini generation failed"

    return ProviderError(kind, message, status, retry_after), safe_headers  # type: ignore[arg-type]


class GeminiClient:
    """One Gemini model client with bounded retries and the shared generation contract."""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if settings.gemini_api_key is None:
            raise ProviderError("not_configured", "GEMINI_API_KEY is not set (backend/.env)")
        self.model = settings.gemini_model
        self.max_output_tokens = settings.gemini_max_output_tokens
        self.policy = generation_policy(settings)
        self._client = client or genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(),
            http_options=_http_options(settings.gemini_timeout_s),
        )
        self._sleep = sleep
        self._clock = clock
        self._cooldown_until = 0.0
        self._cooldown_lock = threading.Lock()

    def cooldown_remaining(self) -> float:
        with self._cooldown_lock:
            return max(0.0, self._cooldown_until - self._clock())

    def _start_cooldown(self, seconds: float) -> None:
        if seconds <= 0:
            return
        with self._cooldown_lock:
            self._cooldown_until = max(self._cooldown_until, self._clock() + seconds)

    def _wait_for_cooldown(self, deadline: Deadline | None) -> float:
        wait = self.cooldown_remaining()
        if wait <= 0:
            return 0.0
        fits = wait <= self.policy.rate_limit_max_wait_s and (
            deadline is None or deadline.remaining() >= wait + MIN_ATTEMPT_S
        )
        if not fits:
            error = ProviderError(
                "rate_limited",
                "Gemini asked the server to wait before another request",
                None,
                round(wait, 1),
            )
            error.provider = "gemini"
            error.model_requested = self.model
            raise error
        self._sleep(wait)
        return round(wait, 3)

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
        del schema_name  # Gemini's structured-output API accepts the schema, but no schema name.
        started = time.perf_counter()
        attempts: list[Attempt] = []
        token_cap = self.max_output_tokens
        if max_completion_tokens is not None:
            token_cap = min(token_cap, max_completion_tokens)
        attempt_limit = self.policy.max_attempts
        if max_attempts is not None:
            attempt_limit = max(1, min(max_attempts, attempt_limit))
        initial_wait = self._wait_for_cooldown(deadline)

        for index in range(attempt_limit):
            remaining = deadline.remaining() if deadline is not None else self.policy.timeout_s
            if deadline is not None and remaining < MIN_ATTEMPT_S:
                error = ProviderError(
                    "deadline_exceeded", "request deadline is too close for Gemini generation"
                )
                error.attempts = attempts
                error.provider = "gemini"
                error.model_requested = self.model
                raise error
            timeout_s = min(self.policy.timeout_s, remaining)
            waited = initial_wait if index == 0 else 0.0
            call_started = time.perf_counter()
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_json_schema=strict_schema(response_json_schema),
                        max_output_tokens=token_cap,
                        http_options=_http_options(timeout_s),
                    ),
                )
            except Exception as exc:
                error, safe_headers = _error_from_exception(exc)
                attempt = Attempt(
                    model=self.model,
                    method="models.generate_content",
                    status=error.status_code,
                    latency_ms=round((time.perf_counter() - call_started) * 1000, 1),
                    error=type(exc).__name__,
                    rate_limit=safe_headers,
                    waited_s=waited or None,
                )
                attempts.append(attempt)
                retry_after = error.retry_after_s
                if error.kind == "rate_limited" and retry_after is not None:
                    self._start_cooldown(retry_after)
                if error.kind not in RETRYABLE_KINDS or index + 1 >= attempt_limit:
                    error.attempts = attempts
                    error.provider = "gemini"
                    error.model_requested = self.model
                    self._log(error.kind, attempts, time.perf_counter() - started)
                    raise error from exc

                backoff = min(
                    self.policy.max_delay_s,
                    self.policy.initial_delay_s * (2**index),
                ) + _JITTER.uniform(0, self.policy.jitter_s)
                wait = max(backoff, retry_after or 0.0)
                if wait > self.policy.rate_limit_max_wait_s or (
                    deadline is not None and deadline.remaining() < wait + MIN_ATTEMPT_S
                ):
                    error.attempts = attempts
                    error.provider = "gemini"
                    error.model_requested = self.model
                    self._log(error.kind, attempts, time.perf_counter() - started)
                    raise error from exc
                self._sleep(wait)
                initial_wait = wait
                continue

            text = getattr(response, "text", None)
            candidates = getattr(response, "candidates", None) or []
            candidate = candidates[0] if candidates else None
            finish_reason_value = getattr(candidate, "finish_reason", None)
            finish_reason = getattr(finish_reason_value, "name", None) or (
                str(finish_reason_value) if finish_reason_value is not None else None
            )
            attempt = Attempt(
                model=self.model,
                method="models.generate_content",
                status=200,
                latency_ms=round((time.perf_counter() - call_started) * 1000, 1),
                waited_s=waited or None,
            )
            attempts.append(attempt)
            if not isinstance(text, str) or not text.strip():
                blocked = any(word in (finish_reason or "").upper() for word in ("SAFETY", "BLOCK"))
                error = ProviderError("blocked" if blocked else "empty", "Gemini returned no answer text")
                error.attempts = attempts
                error.provider = "gemini"
                error.model_requested = self.model
                self._log(error.kind, attempts, time.perf_counter() - started)
                raise error

            metadata = getattr(response, "usage_metadata", None)
            sdk_http_response = getattr(response, "sdk_http_response", None)
            response_headers = getattr(sdk_http_response, "headers", None)
            request_id = None
            if isinstance(response_headers, Mapping):
                request_id = response_headers.get("x-goog-request-id") or response_headers.get("x-request-id")
            generation = GenerationResult(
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
            self._log("ok", attempts, time.perf_counter() - started)
            # JSON parsing/schema validation and the one repair remain in TutorService.
            return generation

        raise AssertionError("bounded Gemini retry loop ended without a result or error")

    def list_models(self) -> list[tuple[str, list[str]]]:
        """List model IDs and supported actions for the startup diagnostic endpoint."""
        try:
            result: list[tuple[str, list[str]]] = []
            for model in self._client.models.list():
                name = getattr(model, "name", None)
                if name:
                    result.append(
                        (
                            str(name).removeprefix("models/"),
                            [str(action) for action in (getattr(model, "supported_actions", None) or [])],
                        )
                    )
            return result
        except Exception as exc:
            error, _ = _error_from_exception(exc)
            error.provider = "gemini"
            error.model_requested = self.model
            raise error from exc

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


def list_models(settings: Settings) -> list[tuple[str, list[str]]]:
    """Create a one-shot SDK client and list model IDs available to the configured API key."""
    client = GeminiClient(settings)
    return client.list_models()
