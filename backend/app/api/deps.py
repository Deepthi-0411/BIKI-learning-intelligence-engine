"""Shared dependencies for the conversation endpoints.

The Gemini generation and embedding clients are created on first use, not at startup, so the API
still starts (and every read-only endpoint works) without GEMINI_API_KEY. One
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

_lock = threading.Lock()


def build_conversation_service(settings: Settings) -> ConversationService:
    from app.services.gemini_factory import build_embedder, build_generation_router
    from app.services.gemini_provider import build_sdk_client
    from app.services.query_rewriter import QueryRewriter
    from app.services.tutor_service import TutorService

    sdk = build_sdk_client(settings)  # one SDK client (one key) for every model
    llm = build_generation_router(settings, sdk)
    return ConversationService(
        settings, TutorService(settings, build_embedder(settings, sdk), llm), QueryRewriter(settings, llm)
    )


def get_conversation_service(request: Request) -> ConversationService:
    state = request.app.state
    service: ConversationService | None = getattr(state, "conversation_service", None)
    if service is not None:
        return service
    settings: Settings = state.settings
    if not settings.gemini_key_configured:
        raise ApiError(
            503,
            "model_not_configured",
            "GEMINI_API_KEY must be configured on the server for tutoring.",
        )
    with _lock:
        if getattr(state, "conversation_service", None) is None:
            state.conversation_service = build_conversation_service(settings)
    return state.conversation_service
