"""Startup check of the configured Gemini model IDs against ``models.list`` for this key.

* Generation: ``GEMINI_MODEL`` (and ``GEMINI_FALLBACK_MODEL`` when set) must be listed and support
  ``generateContent``.
* Embedding: ``GEMINI_EMBEDDING_MODEL`` must be listed and support ``embedContent``.

One ``models.list`` request, no retries, never raises; the result is served at ``GET /health/models``.
Listing proves availability to the key, not capacity: a listed model can still answer 503.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings
from app.services.gemini_provider import list_models
from app.services.provider_http import ProviderError


@dataclass
class ModelCheck:
    model_id: str
    role: str
    ok: bool
    resolved_name: str | None = None
    supported_actions: list[str] = field(default_factory=list)
    error: str | None = None
    provider: str = "gemini"


def _check(model: str, role: str, action: str, available: dict[str, list[str]]) -> ModelCheck:
    actions = available.get(model)
    if actions is None:
        return ModelCheck(model, role, False, error="not listed by Gemini models.list for this key")
    if actions and action not in actions:
        return ModelCheck(model, role, False, model, actions, error=f"model does not support {action}")
    return ModelCheck(model, role, True, model, actions)


def check_models(settings: Settings, client: Any | None = None) -> list[ModelCheck]:
    wanted = [(settings.gemini_model, "generation", "generateContent")]
    if settings.gemini_fallback_model:
        wanted.append((settings.gemini_fallback_model, "generation_fallback", "generateContent"))
    wanted.append((settings.gemini_embedding_model, "embedding", "embedContent"))
    if settings.gemini_api_key is None and client is None:
        return [ModelCheck(m, role, False, error="GEMINI_API_KEY is not set") for m, role, _ in wanted]
    try:
        available = dict(list_models(settings, client))
    except ProviderError as exc:
        return [ModelCheck(m, role, False, error=f"{exc.kind}: {exc}") for m, role, _ in wanted]
    return [_check(m, role, action, available) for m, role, action in wanted]
