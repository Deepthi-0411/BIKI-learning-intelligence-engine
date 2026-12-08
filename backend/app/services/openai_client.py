"""OpenAI structured generation over the shared provider HTTP/retry infrastructure."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import httpx

from app.core.config import Settings
from app.services.deadline import MIN_ATTEMPT_S, Deadline
from app.services.groq_client import GenerationResult, Usage, build_http_client, strict_schema
from app.services.provider_http import Attempt, ProviderError, RetryPolicy, request_json

logger = logging.getLogger(__name__)
OPENAI_BASE_URL = "https://api.openai.com/v1"


def generation_policy(settings: Settings) -> RetryPolicy:
    return RetryPolicy(
        timeout_s=settings.openai_timeout_s,
        max_attempts=settings.openai_max_attempts,
        initial_delay_s=settings.openai_retry_initial_delay_s,
        max_delay_s=settings.openai_retry_max_delay_s,
        jitter_s=settings.openai_retry_jitter_s,
        rate_limit_max_wait_s=settings.openai_rate_limit_max_wait_s,
    )


class OpenAIClient:
    """One OpenAI model client, with its own retry policy and rate-limit cooldown."""

    def __init__(
        self,
        settings: Settings,
        http: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not settings.openai_enabled:
            raise ProviderError("not_configured", "OpenAI generation is disabled")
        if settings.openai_api_key is None:
            raise ProviderError("not_configured", "OPENAI_API_KEY is not set (backend/.env)")
        self.model = settings.openai_generation_model
        self.max_completion_tokens = settings.openai_max_completion_tokens
        self.reasoning_effort = settings.openai_reasoning_effort
        self.policy = generation_policy(settings)
        self._key = settings.openai_api_key
        self._sleep = sleep
        self._clock = clock
        self._http = http or build_http_client(transport)
        self._cooldown_until = 0.0
        self._cooldown_lock = threading.Lock()

    def cooldown_remaining(self) -> float:
        with self._cooldown_lock:
            return max(0.0, self._cooldown_until - self._clock())

    def _start_cooldown(self, seconds: float) -> None:
        with self._cooldown_lock:
            self._cooldown_until = max(self._cooldown_until, self._clock() + seconds)

    def _wait_for_cooldown(self, policy: RetryPolicy, deadline: Deadline | None) -> float | None:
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
            error.provider = "openai"
            error.model_requested = self.model
            logger.warning(
                "openai generation rate_limited_cooldown",
                extra={"event": "openai_generation", "outcome": "rate_limited_cooldown", "attempts": 0},
            )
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
            if not 256 <= max_completion_tokens <= 128000:
                raise ValueError("max_completion_tokens must be between 256 and 128000")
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
        started = time.perf_counter()
        policy = self.policy
        if max_attempts is not None:
            policy = replace(policy, max_attempts=max(1, min(max_attempts, policy.max_attempts)))
        waited = self._wait_for_cooldown(policy, deadline)
        try:
            result = request_json(
                self._http,
                "POST",
                f"{OPENAI_BASE_URL}/chat/completions",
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
                provider="openai",
                initial_wait_s=waited,
            )
        except ProviderError as error:
            if error.kind == "rate_limited" and error.retry_after_s:
                self._start_cooldown(error.retry_after_s)
            error.provider = "openai"
            error.model_requested = self.model
            self._log(error.kind, error.attempts, None)
            raise

        latency_ms = (time.perf_counter() - started) * 1000
        response = result.body
        choices = response.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = choice.get("message") or {}
        finish_reason = choice.get("finish_reason")
        text = message.get("content") or ""
        if not text.strip():
            kind = "blocked" if finish_reason == "content_filter" else "empty"
            error = ProviderError(kind, f"the model returned no text (finish_reason={finish_reason})")  # type: ignore[arg-type]
            error.attempts = result.attempts
            error.provider = "openai"
            error.model_requested = self.model
            error.model_used = str(response.get("model") or self.model)
            error.status_code = result.attempts[-1].status if result.attempts else 200
            self._log(kind, result.attempts, latency_ms)
            raise error

        usage = response.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        generation = GenerationResult(
            text=text,
            model_requested=self.model,
            model_used=str(response.get("model") or self.model),
            model_version=response.get("system_fingerprint"),
            response_id=response.get("id"),
            finish_reason=finish_reason,
            usage=Usage(
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                details.get("reasoning_tokens") if isinstance(details, dict) else None,
            ),
            latency_ms=latency_ms,
            attempts=result.attempts,
            provider="openai",
        )
        self._log("ok", result.attempts, latency_ms)
        return generation

    def _log(self, outcome: str, attempts: list[Attempt], latency_ms: float | None) -> None:
        logger.log(
            logging.INFO if outcome == "ok" else logging.WARNING,
            "openai generation %s",
            outcome,
            extra={
                "event": "openai_generation",
                "outcome": outcome,
                "model_requested": self.model,
                "attempts": len(attempts),
                "http_statuses": [a.status for a in attempts],
                "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
            },
        )


def list_models(settings: Settings, http: httpx.Client | None = None, timeout_s: float = 15.0) -> list[str]:
    """Return model IDs visible to this OpenAI API project; one request and no retries."""
    if not settings.openai_enabled:
        raise ProviderError("not_configured", "OpenAI generation is disabled")
    if settings.openai_api_key is None:
        raise ProviderError("not_configured", "OPENAI_API_KEY is not set (backend/.env)")
    policy = RetryPolicy(timeout_s, 1, 0, 0, 0, 0)
    result = request_json(
        http or build_http_client(),
        "GET",
        f"{OPENAI_BASE_URL}/models",
        model=settings.openai_generation_model,
        operation="models.list",
        policy=policy,
        headers={"Authorization": f"Bearer {settings.openai_api_key.get_secret_value()}"},
        provider="openai",
    )
    return [str(model.get("id")) for model in result.body.get("data") or [] if isinstance(model, dict)]
