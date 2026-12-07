"""Alembic environment.

The database URL comes from application settings (DATABASE_URL or POSTGRES_*), never
from alembic.ini. Tests pass an explicit URL through ``config.attributes["database_url"]``
so migrations can run against the isolated test database.
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import URL

import app.models  # noqa: F401  (registers all tables on Base.metadata)
from app.core.config import get_settings
from app.models.base import Base

config = context.config

# Programmatic callers (tests) set configure_logger=False to keep their logging setup.
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _database_url() -> URL | str:
    explicit = config.attributes.get("database_url")
    if explicit is not None:
        return explicit
    return get_settings().sqlalchemy_url


def run_migrations_offline() -> None:
    url = _database_url()
    if isinstance(url, URL):
        # Offline mode only renders SQL; hide the password in the emitted script.
        url = url.render_as_string(hide_password=True)
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = create_engine(_database_url(), poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
