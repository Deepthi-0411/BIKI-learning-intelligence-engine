"""FastAPI application factory.

Run locally (from backend/):  uv run uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from app import __version__
from app.api.errors import install_error_handlers
from app.api.health import router as health_router
from app.api.sessions import router as sessions_router
from app.api.students import router as students_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.database.session import build_engine, build_ready_engine, build_session_factory

logger = logging.getLogger("app")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "starting %s %s (env=%s, db=%s, generation_model=%s, embedding_model=%s/%dd, "
            "gemini_key_configured=%s)",
            settings.app_name,
            __version__,
            settings.app_env,
            settings.database_url_for_logs(),
            settings.gemini_generation_model,
            settings.gemini_embedding_model,
            settings.embedding_dimensions,
            settings.gemini_key_configured,
            extra={"event": "startup"},
        )
        yield
        app.state.engine.dispose()
        app.state.ready_executor.shutdown(wait=False, cancel_futures=True)
        app.state.ready_engine.dispose()
        logger.info("shutdown complete", extra={"event": "shutdown"})

    app = FastAPI(
        title="B.I.K.I. Academic AI API",
        version=__version__,
        description="Context-aware academic tutor for CBSE/NCERT Class 9 Physics. "
        "Milestone 3: health, students, sessions and the historical/live conversation timeline.",
        lifespan=lifespan,
    )
    engine = build_engine(settings)
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = build_session_factory(engine)
    app.state.ready_engine = build_ready_engine(settings)  # short-timeout probe engine
    # Small dedicated pool for the readiness deadline: a hung probe can never occupy more than 2 threads.
    app.state.ready_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ready-probe")

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 1)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    install_error_handlers(app)
    app.include_router(health_router)
    app.include_router(students_router)
    app.include_router(sessions_router)
    return app


def __getattr__(name: str) -> FastAPI:
    # Lazy module attribute so importing app.main (e.g. in tests) doesn't require a configured DB.
    if name == "app":
        application = create_app()
        globals()["app"] = application
        return application
    raise AttributeError(name)
