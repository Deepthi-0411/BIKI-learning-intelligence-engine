"""Primary/fallback routing over Gemini models with the shared JSON generation contract.

``GEMINI_MODEL`` is the primary; ``GEMINI_FALLBACK_MODEL`` (optional) is a second Gemini model
with its own per-model quota and capacity. One logical generation:

1. goes to the primary, unless the primary's breaker is open (repeated availability or rate-limit
   failures), in which case it goes straight to the fallback;
2. if the primary fails with a transient kind (``FALLBACK_KINDS``) and the deadline allows another
   attempt (time and the turn's request budget, ``TUTOR_MAX_GENERATION_REQUESTS``), it is sent
   once to the fallback.

The breaker (``GEMINI_MODEL_BREAKER_*``) is what makes an *extended* outage cheap: measured on
2026-12-08, ``gemini-3.5-flash-lite`` returned 503 on every request for long stretches; without the
breaker each turn would spend its retries on the primary before reaching the fallback. Malformed
requests and auth errors never trip the breaker or switch models.

Results and errors carry ``model_requested`` (the model the call was sent to), so the tutor can
pin a format repair to the model that produced the output and try the other model once after a
failed repair (``alternate_model``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any, Protocol

from app.core.config import Settings
from app.services.circuit_breaker import CircuitBreaker
from app.services.deadline import Deadline
from app.services.generation_types import GenerationResult
from app.services.provider_http import ProviderError

logger = logging.getLogger(__name__)

FALLBACK_KINDS = frozenset(
    {"rate_limited", "quota_exhausted", "unavailable", "server_error", "timeout", "not_configured"}
)
# Failures that say the model is unavailable to us right now (they count towards its breaker).
BREAKER_KINDS = frozenset({"rate_limited", "quota_exhausted", "unavailable", "server_error", "timeout"})


class GenerationProvider(Protocol):
    model: str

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
    ) -> GenerationResult: ...


class GenerationRouter:
    """Route each logical generation through the primary Gemini model, then the fallback model."""

    provider = "gemini"

    def __init__(self, settings: Settings, clients: Sequence[GenerationProvider]) -> None:
        if not clients:
            raise ValueError("at least one generation client is required")
        self.settings = settings
        self.clients = {c.model: c for c in clients}
        self.primary_model = clients[0].model
        self.fallback_model = clients[1].model if len(clients) > 1 else None
        self.model = self.primary_model
        self.breakers = {
            m: CircuitBreaker(
                f"gemini:{m}",
                settings.gemini_model_breaker_failure_threshold,
                settings.gemini_model_breaker_reset_s,
            )
            for m in self.clients
        }

    # Kept for TutorService's diagnostics (provider label and whether a fallback exists).
    @property
    def primary_provider(self) -> str:
        return self.provider

    @property
    def fallback_configured(self) -> bool:
        return self.fallback_model is not None

    def alternate_model(self, model: str | None) -> str | None:
        if model == self.primary_model:
            return self.fallback_model
        if model == self.fallback_model:
            return self.primary_model
        return None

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
        model_override: str | None = None,
    ) -> GenerationResult:
        arguments: dict[str, Any] = {
            "system_instruction": system_instruction,
            "contents": contents,
            "response_json_schema": response_json_schema,
            "deadline": deadline,
            "schema_name": schema_name,
            "max_attempts": max_attempts,
            "max_completion_tokens": max_completion_tokens,
            "thinking_level": thinking_level,
        }
        if model_override is not None:
            return self.generate_json_on(model_override, **arguments)

        started = time.perf_counter()
        first, second = self.primary_model, self.fallback_model
        skipped_reason: str | None = None
        if second is not None and not self.breakers[first].allow():
            # Primary is in an outage window: go straight to the fallback, keep the primary as backup.
            first, second = second, first
            skipped_reason = "primary_breaker_open"
        try:
            result = self.generate_json_on(first, **arguments)
            if skipped_reason:
                result.provider_fallback_reason = skipped_reason
            return result
        except ProviderError as first_error:
            if skipped_reason and first_error.provider_fallback_reason is None:
                first_error.provider_fallback_reason = skipped_reason
            if second is None or first_error.kind not in FALLBACK_KINDS:
                raise
            if deadline is not None and not deadline.can_start_attempt():
                first_error.provider_fallback_reason = "deadline_exceeded"
                raise
            if deadline is not None and deadline.requests.exhausted():
                first_error.provider_fallback_reason = "request_budget"
                raise
            # A fallback out of quota for the day cannot stand in for the primary, so the primary is
            # tried even while its breaker is open: waiting for the quota would take hours.
            out_for_the_day = first_error.kind == "quota_exhausted"
            if second == self.primary_model and not out_for_the_day and not self.breakers[second].allow():
                raise  # both models are in an outage window
            try:
                result = self.generate_json_on(second, **arguments)
            except ProviderError as second_error:
                # Report the model that can answer first: a fallback that is out for the day must not
                # tell the student to wait hours when the primary is only briefly busy.
                error = second_error
                if second_error.kind == "quota_exhausted" and first_error.kind != "quota_exhausted":
                    error = first_error
                error.provider_fallback_reason = first_error.kind
                error.attempts = [*first_error.attempts, *second_error.attempts]
                error.primary_error_kind = first_error.kind
                raise error from (first_error if error is second_error else second_error)
            result.provider_fallback_reason = first_error.kind
            result.attempts = [*first_error.attempts, *result.attempts]
            result.latency_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "generation model fallback",
                extra={
                    "event": "generation_model_fallback",
                    "from_model": first,
                    "to_model": second,
                    "reason": first_error.kind,
                },
            )
            return result

    def generate_json_on(self, model: str, **arguments: Any) -> GenerationResult:
        client = self.clients.get(model)
        if client is None:
            error = ProviderError("not_configured", f"Gemini model {model} is not configured")
            error.provider = self.provider
            error.model_requested = model
            raise error
        breaker = self.breakers[model]
        try:
            result = client.generate_json(**arguments)
        except ProviderError as error:
            error.provider = self.provider
            error.model_requested = model
            # A local refusal (cooldown or RPM budget) sent nothing: it says nothing new about the model.
            if error.kind in BREAKER_KINDS and error.attempts:
                breaker.record_failure()
            else:
                breaker.release()
            raise
        breaker.record_success()
        result.provider = self.provider
        result.model_requested = model
        return result

    def breaker_states(self) -> dict[str, str]:
        return {model: breaker.state for model, breaker in self.breakers.items()}
