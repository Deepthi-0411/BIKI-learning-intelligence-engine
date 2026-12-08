"""Liveness and readiness probes.

* ``GET /health``: process is up. Never touches the database, so it stays cheap
  and cannot fail because of a dependency.
* ``GET /health/ready``: the database is reachable, pgvector is installed and
  migrations are applied. Returns 503 with a safe body otherwise.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from app import __version__
from app.core.config import Settings
from app.schemas.health import LivenessResponse, ModelsResponse, ReadinessChecks, ReadinessResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health", response_model=LivenessResponse, summary="Liveness probe (no DB access)")
def health(request: Request) -> LivenessResponse:
    settings: Settings = request.app.state.settings
    return LivenessResponse(app=settings.app_name, version=__version__, environment=settings.app_env)


def _probe_database(engine: Engine) -> tuple[str | None, str | None]:
    """Return (pgvector version, alembic revision). Raises SQLAlchemyError if unreachable."""
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
        pgvector_version = conn.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
        has_alembic_table = conn.execute(
            text("SELECT to_regclass('alembic_version') IS NOT NULL")
        ).scalar_one()
        revision = (
            conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()
            if has_alembic_table
            else None
        )
    return pgvector_version, revision


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe: database, pgvector and migrations",
    responses={503: {"model": ReadinessResponse, "description": "A dependency is not ready"}},
)
def ready(request: Request) -> JSONResponse:
    settings: Settings = request.app.state.settings
    executor: ThreadPoolExecutor = request.app.state.ready_executor
    engine: Engine = request.app.state.ready_engine
    # Hard deadline: connect_timeout alone cannot honour 1 s (libpq clamps it to 2 s, and on
    # Windows even a refused localhost connect takes ~2 s). The abandoned attempt finishes in
    # the background within the engine's own connect_timeout.
    future = executor.submit(_probe_database, engine)
    try:
        pgvector_version, revision = future.result(timeout=settings.db_ready_timeout_seconds)
    except (SQLAlchemyError, FutureTimeoutError) as exc:
        # Log only the exception type: driver messages can include host, port and user.
        logger.error(
            "readiness check failed: database unreachable",
            extra={"event": "readiness_failed", "error_type": type(exc).__name__},
        )
        body = ReadinessResponse(
            status="not_ready",
            checks=ReadinessChecks(database="unreachable", pgvector="unknown", migrations="unknown"),
            error="database_unavailable",
        )
        return JSONResponse(status_code=503, content=body.model_dump())

    checks = ReadinessChecks(
        database="ok",
        pgvector="ok" if pgvector_version else "missing",
        migrations="ok" if revision else "not_applied",
    )
    is_ready = checks.pgvector == "ok" and checks.migrations == "ok"
    error = None
    if not is_ready:
        error = "migrations_not_applied" if checks.migrations != "ok" else "pgvector_missing"
        logger.warning("readiness check failed", extra={"event": "readiness_failed", "error_type": error})
    body = ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        checks=checks,
        pgvector_version=pgvector_version,
        alembic_revision=revision,
        error=error,
    )
    return JSONResponse(status_code=200 if is_ready else 503, content=body.model_dump())


@router.get(
    "/health/models",
    response_model=ModelsResponse,
    summary="Result of the startup check of configured generation and embedding model IDs",
)
def models(request: Request) -> ModelsResponse:
    state = getattr(request.app.state, "model_check", None)
    if state is None:
        return ModelsResponse(status="disabled")
    return state
