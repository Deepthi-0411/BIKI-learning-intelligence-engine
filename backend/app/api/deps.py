"""Shared dependencies for the conversation endpoints.

The Gemini clients are created on first use, not at startup, so the API still starts (and every
read-only endpoint works) without GEMINI_API_KEY. One ``ConversationService`` per app keeps one
embedding circuit breaker per process. Tests set ``app.state.conversation_service`` to a service
built over scripted transports, so they never reach Google.
"""

from __future__ import annotations

import threading

from fastapi import Request

from app.core.config import Settings
from app.core.errors import ApiError
from app.services.conversation_service import ConversationService

_lock = threading.Lock()


def build_conversation_service(settings: Settings) -> ConversationService:
    from app.ingestion.embedder import GeminiEmbedder
    from app.services.gemini_client import GeminiClient
    from app.services.query_rewriter import QueryRewriter
    from app.services.tutor_service import TutorService

    llm = GeminiClient(settings)
    return ConversationService(
        settings, TutorService(settings, GeminiEmbedder(settings), llm), QueryRewriter(settings, llm)
    )


def get_conversation_service(request: Request) -> ConversationService:
    state = request.app.state
    service: ConversationService | None = getattr(state, "conversation_service", None)
    if service is not None:
        return service
    settings: Settings = state.settings
    if settings.gemini_api_key is None:
        raise ApiError(503, "model_not_configured", "The tutor model is not configured on the server.")
    with _lock:
        if getattr(state, "conversation_service", None) is None:
            state.conversation_service = build_conversation_service(settings)
    return state.conversation_service
