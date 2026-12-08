"""Primary/fallback routing around provider clients with the shared JSON generation contract."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Any, Protocol

from app.core.config import Settings
from app.services.deadline import Deadline
from app.services.groq_client import GenerationResult
from app.services.provider_http import ProviderError

logger = logging.getLogger(__name__)

FALLBACK_KINDS = frozenset(
    {"rate_limited", "quota_exhausted", "unavailable", "server_error", "timeout", "not_configured"}
)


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
    ) -> GenerationResult: ...


class GenerationRouter:
    """Route each logical generation through the primary, then its configured fallback."""

    def __init__(self, settings: Settings, providers: Mapping[str, GenerationProvider]) -> None:
        self.settings = settings
        self.primary_provider = settings.primary_generation_provider
        self.fallback_provider = (
            settings.generation_fallback_provider
            if settings.openai_enabled or settings.generation_fallback_provider != "openai"
            else None
        )
        self.providers = dict(providers)
        self.model = settings.generation_model_for(self.primary_provider)

    @property
    def fallback_configured(self) -> bool:
        return self.fallback_provider is not None and self.fallback_provider in self.providers

    def alternate_provider(self, provider: str) -> str | None:
        if provider == self.primary_provider:
            return self.fallback_provider
        if provider == self.fallback_provider:
            return self.primary_provider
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
        provider_override: str | None = None,
    ) -> GenerationResult:
        arguments = {
            "system_instruction": system_instruction,
            "contents": contents,
            "response_json_schema": response_json_schema,
            "deadline": deadline,
            "schema_name": schema_name,
            "max_attempts": max_attempts,
            "max_completion_tokens": max_completion_tokens,
        }
        if provider_override is not None:
            return self.generate_json_on(provider_override, **arguments)

        started = time.perf_counter()
        try:
            return self.generate_json_on(self.primary_provider, **arguments)
        except ProviderError as primary_error:
            primary_error.provider = getattr(primary_error, "provider", self.primary_provider)
            fallback = self.fallback_provider
            if primary_error.kind not in FALLBACK_KINDS or fallback is None:
                primary_error.provider_fallback_reason = (
                    "not_configured" if fallback is not None and fallback not in self.providers else None
                )
                raise
            if not self._deadline_allows_fallback(deadline):
                primary_error.provider_fallback_reason = "deadline_exceeded"
                raise
            try:
                result = self.generate_json_on(fallback, **arguments)
            except ProviderError as fallback_error:
                fallback_error.provider = fallback
                fallback_error.provider_fallback_reason = primary_error.kind
                fallback_error.attempts = [*primary_error.attempts, *fallback_error.attempts]
                fallback_error.model_requested = self.model
                fallback_error.primary_error_kind = primary_error.kind
                raise fallback_error from primary_error

            result.provider = fallback
            result.provider_fallback_reason = primary_error.kind
            result.model_requested = self.model
            result.attempts = [*primary_error.attempts, *result.attempts]
            result.latency_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "generation provider fallback",
                extra={
                    "event": "generation_provider_fallback",
                    "from_provider": self.primary_provider,
                    "to_provider": fallback,
                    "reason": primary_error.kind,
                },
            )
            return result

    def generate_json_on(self, provider: str, **arguments: Any) -> GenerationResult:
        client = self.providers.get(provider)
        if client is None:
            error = ProviderError("not_configured", f"{provider} generation provider is not configured")
            error.provider = provider
            error.model_requested = self.settings.generation_model_for(provider)
            raise error
        try:
            result = client.generate_json(**arguments)
        except ProviderError as error:
            error.provider = provider
            error.model_requested = self.settings.generation_model_for(provider)
            raise
        result.provider = provider
        return result

    @staticmethod
    def _deadline_allows_fallback(deadline: Deadline | None) -> bool:
        return deadline is None or deadline.can_start_attempt()
