"""Shared dependencies for the conversation endpoints.

The generation and Cohere clients are created on first use, not at startup, so the API still starts
(and every read-only endpoint works) without a generation key or COHERE_API_KEY. One
``ConversationService`` per app keeps one embedding circuit breaker per process. Tests set
``app.state.conversation_service`` to a service built over scripted transports, so they never
reach a provider.
"""

from __future__ import annotations

import threading

from fastapi import Request

from app.core.config import Settings
from app.core.errors import ApiError
from app.services.conversation_service import ConversationService
from app.services.generation_router import GenerationProvider, GenerationRouter

_lock = threading.Lock()


def build_conversation_service(settings: Settings) -> ConversationService:
    from app.ingestion.embedder import CohereEmbedder
    from app.services.gemini_provider import GeminiClient
    from app.services.groq_client import GroqClient
    from app.services.openai_client import OpenAIClient
    from app.services.query_rewriter import QueryRewriter
    from app.services.tutor_service import TutorService

    providers: dict[str, GenerationProvider] = {}
    if settings.groq_api_key is not None:
        providers["groq"] = GroqClient(settings)
    if settings.openai_key_configured:
        providers["openai"] = OpenAIClient(settings)
    if settings.gemini_key_configured:
        providers["gemini"] = GeminiClient(settings)
    llm = GenerationRouter(settings, providers)
    return ConversationService(
        settings, TutorService(settings, CohereEmbedder(settings), llm), QueryRewriter(settings, llm)
    )


def get_conversation_service(request: Request) -> ConversationService:
    state = request.app.state
    service: ConversationService | None = getattr(state, "conversation_service", None)
    if service is not None:
        return service
    settings: Settings = state.settings
    if not settings.generation_provider_configured or settings.cohere_api_key is None:
        raise ApiError(
            503,
            "model_not_configured",
            "A generation provider and Cohere embeddings must be configured on the server.",
        )
    with _lock:
        if getattr(state, "conversation_service", None) is None:
            state.conversation_service = build_conversation_service(settings)
    return state.conversation_service
