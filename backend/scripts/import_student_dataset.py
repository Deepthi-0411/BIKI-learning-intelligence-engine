"""Validate, then idempotently import the student dataset into PostgreSQL.

Usage (from backend/, with the database running and migrated):
    uv run python -m scripts.import_student_dataset [--path PATH]

Running it again changes nothing and reports every row as unchanged.
Exit codes: 0 imported (or already present) · 1 validation failed or conflicting rows in the DB
· 2 file unreadable / schema mismatch · 3 database unreachable or not migrated.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy.exc import SQLAlchemyError

from app.core.config import Settings
from app.database.session import build_engine, build_session_factory
from app.ingestion.student_dataset_importer import DatasetImportError, import_dataset
from app.ingestion.student_dataset_loader import DEFAULT_DATASET_PATH, DatasetLoadError, load_dataset

EXIT_OK, EXIT_INVALID, EXIT_LOAD_ERROR, EXIT_DB_ERROR = 0, 1, 2, 3


def main(
    argv: list[str] | None = None,
    out: Callable[[str], None] = print,
    settings: Settings | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", type=Path, default=DEFAULT_DATASET_PATH)
    args = parser.parse_args(argv)

    try:
        loaded = load_dataset(args.path)
    except DatasetLoadError as exc:
        out(f"LOAD ERROR\n{exc}")
        return EXIT_LOAD_ERROR

    settings = settings or Settings()
    engine = build_engine(settings)
    out(f"database: {settings.database_url_for_logs()}")
    try:
        with build_session_factory(engine)() as db:
            result = import_dataset(db, loaded)
    except DatasetImportError as exc:
        out(f"IMPORT REFUSED\n{exc}")
        return EXIT_INVALID
    except SQLAlchemyError as exc:
        # Only the class name: driver messages can contain host, port and user.
        out(
            f"DATABASE ERROR ({type(exc).__name__}). "
            "Is PostgreSQL running and `alembic upgrade head` applied?"
        )
        return EXIT_DB_ERROR
    finally:
        engine.dispose()

    out(f"dataset version {result.dataset_version}, sha256 {result.sha256}")
    for name, counts in (
        ("students", result.students),
        ("sessions", result.sessions),
        ("assessment_interactions", result.interactions),
    ):
        out(f"  {name:<24} inserted {counts.inserted:>3}   unchanged {counts.unchanged:>3}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
