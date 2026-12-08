"""Build the Gemini generation router and embedder from settings (one SDK client, one key)."""

from __future__ import annotations

from typing import Any

from app.core.config import Settings
from app.ingestion.embedder import GeminiEmbedder
from app.services.gemini_provider import GeminiClient, build_sdk_client
from app.services.generation_router import GenerationProvider, GenerationRouter


def build_generation_router(settings: Settings, sdk: Any | None = None) -> GenerationRouter:
    """``GEMINI_MODEL`` first, then ``GEMINI_FALLBACK_MODEL`` when set. Raises ProviderError without a key."""
    sdk = sdk if sdk is not None else build_sdk_client(settings)
    clients: list[GenerationProvider] = [
        GeminiClient(settings, m, client=sdk) for m in settings.generation_models
    ]
    return GenerationRouter(settings, clients)


def build_embedder(settings: Settings, sdk: Any | None = None, **kwargs: Any) -> GeminiEmbedder:
    return GeminiEmbedder(settings, client=sdk, **kwargs)
