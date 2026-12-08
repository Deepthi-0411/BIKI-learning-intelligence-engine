"""Startup check of the configured model IDs against the providers' model endpoints.

* Generation: configured Groq and OpenAI model lists must include their model IDs; Gemini must list
  the model and support generateContent.
* Embedding: ``GET https://api.cohere.com/v1/models/{COHERE_EMBEDDING_MODEL}`` must exist and,
  when it lists its endpoints, include ``embed``.

One request each, no retries, never raises; the result is served at ``GET /health/models``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from app.core.config import Settings
from app.ingestion.embedder import get_model
from app.services.gemini_provider import GeminiClient
from app.services.groq_client import list_models
from app.services.openai_client import list_models as list_openai_models
from app.services.provider_http import ProviderError


@dataclass
class ModelCheck:
    model_id: str
    role: str
    ok: bool
    resolved_name: str | None = None
    supported_actions: list[str] = field(default_factory=list)
    error: str | None = None
    provider: str = ""


def check_generation(settings: Settings, http: httpx.Client | None = None) -> ModelCheck:
    model = settings.groq_generation_model
    if settings.groq_api_key is None:
        return ModelCheck(model, "generation", False, error="GROQ_API_KEY is not set", provider="groq")
    try:
        ids = list_models(settings, http)
    except ProviderError as exc:
        return ModelCheck(model, "generation", False, error=f"{exc.kind}: {exc}", provider="groq")
    if model not in ids:
        return ModelCheck(
            model, "generation", False, error="not listed by GET /openai/v1/models", provider="groq"
        )
    return ModelCheck(
        model,
        "generation",
        True,
        resolved_name=model,
        supported_actions=["chat.completions"],
        provider="groq",
    )


def check_openai_generation(settings: Settings, http: httpx.Client | None = None) -> ModelCheck:
    model = settings.openai_generation_model
    if not settings.openai_enabled:
        return ModelCheck(
            model, "generation", False, error="OpenAI generation is disabled", provider="openai"
        )
    if settings.openai_api_key is None:
        return ModelCheck(model, "generation", False, error="OPENAI_API_KEY is not set", provider="openai")
    try:
        ids = list_openai_models(settings, http)
    except ProviderError as exc:
        return ModelCheck(model, "generation", False, error=f"{exc.kind}: {exc}", provider="openai")
    if model not in ids:
        return ModelCheck(model, "generation", False, error="not listed by GET /v1/models", provider="openai")
    return ModelCheck(
        model,
        "generation",
        True,
        resolved_name=model,
        supported_actions=["chat.completions"],
        provider="openai",
    )


def check_gemini_generation(settings: Settings) -> ModelCheck:
    model = settings.gemini_model
    if settings.gemini_api_key is None:
        return ModelCheck(model, "generation", False, error="GEMINI_API_KEY is not set", provider="gemini")
    try:
        available = GeminiClient(settings).list_models()
    except ProviderError as exc:
        return ModelCheck(model, "generation", False, error=exc.kind, provider="gemini")
    matching = next(((name, actions) for name, actions in available if name == model), None)
    if matching is None:
        return ModelCheck(
            model,
            "generation",
            False,
            error="not listed by Gemini models.list",
            provider="gemini",
        )
    name, actions = matching
    if actions and "generateContent" not in actions:
        return ModelCheck(
            model,
            "generation",
            False,
            resolved_name=name,
            supported_actions=actions,
            error="model does not support generateContent",
            provider="gemini",
        )
    return ModelCheck(
        model,
        "generation",
        True,
        resolved_name=name,
        supported_actions=actions,
        provider="gemini",
    )


def check_embedding(settings: Settings, http: httpx.Client | None = None) -> ModelCheck:
    model = settings.cohere_embedding_model
    if settings.cohere_api_key is None:
        return ModelCheck(model, "embedding", False, error="COHERE_API_KEY is not set", provider="cohere")
    try:
        body = get_model(settings, http)
    except ProviderError as exc:
        return ModelCheck(model, "embedding", False, error=f"{exc.kind}: {exc}", provider="cohere")
    endpoints = [str(e) for e in body.get("endpoints") or []]
    ok = not endpoints or "embed" in endpoints
    error = None if ok else "does not support the embed endpoint"
    if ok and body.get("is_deprecated"):
        error = "the model is marked deprecated"
    return ModelCheck(model, "embedding", ok, body.get("name"), endpoints, error, provider="cohere")


def check_models(settings: Settings) -> list[ModelCheck]:
    return [
        check_generation(settings),
        check_openai_generation(settings),
        check_gemini_generation(settings),
        check_embedding(settings),
    ]
