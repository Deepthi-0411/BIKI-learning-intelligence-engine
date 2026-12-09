"""Shared fixtures.

Tests run against the real Docker Postgres but on a separate database,
``<POSTGRES_DB>_test``, created on demand. The development database is never touched.

Isolation from the developer's .env: only the database settings may come from the .env files.
Every model, retrieval and conversation setting is pinned to its code default through real
environment variables (which win over .env files), and GEMINI_API_KEY is blanked, so a local
configuration (another model, a different tau) can never change a test's outcome and no test can
reach the real API by accident. The opt-in live suite (RUN_LIVE_PROVIDERS=1) keeps the real key.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import BACKEND_DIR, Settings
from app.main import create_app

TEST_DB_SUFFIX = "_test"
PINNED_PREFIXES = (
    "gemini_",
    "embedding_",
    "retrieval_",
    "history_",
    "rewrite_",
    "tutor_",
    "provider_",
    "generate_",
    "evaluation_",
    "challenge_",
)


def _pin_model_settings() -> None:
    for name, field in Settings.model_fields.items():
        if not name.startswith(PINNED_PREFIXES):
            continue
        if name == "gemini_api_key" and os.environ.get("RUN_LIVE_PROVIDERS") == "1":
            continue
        default = field.default
        value = "" if default is None else str(default).lower() if isinstance(default, bool) else str(default)
        os.environ[name.upper()] = value


_pin_model_settings()


def _assert_test_database(url: URL) -> None:
    # Guard against ever running destructive steps on a non-test database.
    if not (url.database or "").endswith(TEST_DB_SUFFIX):
        raise RuntimeError(f"Refusing to use non-test database {url.database!r}")


def alembic_config(url: URL) -> Config:
    _assert_test_database(url)
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.attributes["database_url"] = url
    cfg.attributes["configure_logger"] = False
    return cfg


def settings_for(url: URL, **overrides: object) -> Settings:
    return Settings(
        database_url=url.render_as_string(hide_password=False),
        app_env="test",
        # No API keys: app tests can never reach a provider. Conversation tests inject scripted clients.
        **{
            "provider_startup_check": False,
            "gemini_api_key": None,
            **overrides,
        },
    )


def closed_port() -> int:
    """A localhost TCP port with nothing listening on it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def test_db_url() -> URL:
    dev_url = Settings().sqlalchemy_url
    url = dev_url.set(database=f"{dev_url.database}{TEST_DB_SUFFIX}")
    _assert_test_database(url)

    admin = create_engine(dev_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": url.database}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    except OperationalError as exc:
        if "password authentication failed" in str(exc):
            pytest.fail(
                "PostgreSQL is running but rejected the credentials. POSTGRES_USER/POSTGRES_PASSWORD in "
                ".env must match the values the database volume was first initialised with "
                "(changing .env later does not change the password). See README > Troubleshooting.",
                pytrace=False,
            )
        pytest.fail(
            "Cannot reach PostgreSQL for tests. Start it with `docker compose up -d` "
            f"from the repository root. ({type(exc).__name__})",
            pytrace=False,
        )
    finally:
        admin.dispose()
    return url


@pytest.fixture(scope="session")
def migrated_db(test_db_url: URL) -> URL:
    command.upgrade(alembic_config(test_db_url), "head")
    return test_db_url


@pytest.fixture
def client(migrated_db: URL) -> Iterator[TestClient]:
    with TestClient(create_app(settings_for(migrated_db))) as c:
        yield c


@pytest.fixture
def unreachable_db_url(test_db_url: URL) -> URL:
    return test_db_url.set(host="127.0.0.1", port=closed_port())


@pytest.fixture
def db_factory(migrated_db: URL) -> Iterator[sessionmaker[Session]]:
    _assert_test_database(migrated_db)
    engine = create_engine(migrated_db)
    try:
        yield sessionmaker(bind=engine, expire_on_commit=False)
    finally:
        engine.dispose()


@pytest.fixture
def imported_db(db_factory: sessionmaker[Session]) -> Iterator[sessionmaker[Session]]:
    """The supplied dataset imported into the test DB (idempotent). Live sessions are removed afterwards."""
    from app.ingestion.student_dataset_importer import import_dataset
    from app.ingestion.student_dataset_loader import load_dataset

    with db_factory() as db:
        import_dataset(db, load_dataset())
    try:
        yield db_factory
    finally:
        with db_factory() as db:
            db.execute(text("DELETE FROM sessions WHERE origin = 'live'"))
            db.commit()
