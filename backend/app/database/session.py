"""Engine and session factory.

The engine is created per application instance (see ``app.main.create_app``) and
stored on ``app.state`` so tests can build an app against a different database
without touching module-level globals.
"""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import Request
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from app.core.config import Settings


def build_engine(settings: Settings) -> Engine:
    return create_engine(
        settings.sqlalchemy_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
        pool_timeout=settings.db_connect_timeout_s,
        connect_args={"connect_timeout": settings.db_connect_timeout_s},
    )


def build_ready_engine(settings: Settings) -> Engine:
    """Engine used only by ``GET /health/ready``.

    * Its own short ``connect_timeout`` (DB_READY_TIMEOUT_SECONDS), so an attempt against a
      database that is shutting down or not answering ends quickly. psycopg/libpq enforce a
      2-second minimum, so the endpoint also applies a hard deadline (see app/api/health.py).
    * ``statement_timeout`` bounds the probe queries once connected.
    * ``NullPool``: every probe opens a fresh connection, so it measures real connectivity
      and never takes a slot from (or waits on) the request pool.
    """
    timeout_s = settings.db_ready_timeout_seconds
    return create_engine(
        settings.sqlalchemy_url,
        poolclass=NullPool,
        connect_args={
            "connect_timeout": timeout_s,
            "options": f"-c statement_timeout={timeout_s * 1000}",
        },
    )


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db(request: Request) -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed."""
    factory: sessionmaker[Session] = request.app.state.session_factory
    with factory() as session:
        yield session
