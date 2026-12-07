"""Validate the supplied student interaction dataset without touching the database or the file.

Usage (from backend/):
    uv run python -m scripts.validate_student_dataset [--path PATH]

Prints the counts, the per-session summary and every rule violation.
Exit codes: 0 valid · 1 rule violations · 2 file missing, not JSON, or schema mismatch.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):  # allow `python scripts/validate_student_dataset.py` as well as `-m`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingestion.student_dataset_loader import (
    DEFAULT_DATASET_PATH,
    EXPECTED_INTERACTIONS,
    EXPECTED_INTERACTIONS_PER_SESSION,
    EXPECTED_SESSIONS,
    EXPECTED_STUDENTS,
    DatasetLoadError,
    ValidationReport,
    load_dataset,
    validate_dataset,
)

EXIT_OK, EXIT_INVALID, EXIT_LOAD_ERROR = 0, 1, 2


def print_report(report: ValidationReport, out: Callable[[str], None] = print) -> None:
    out(f"sha256            {report.sha256}")
    out(f"dataset version   {report.dataset_version}")
    out(f"students          {report.student_count} (expected {EXPECTED_STUDENTS})")
    out(f"sessions          {report.session_count} (expected {EXPECTED_SESSIONS})")
    out(f"interactions      {report.interaction_count} (expected {EXPECTED_INTERACTIONS})")
    out(f"per session       expected {EXPECTED_INTERACTIONS_PER_SESSION}")
    for s in report.sessions:
        out(
            f"  {s.session_id:<12} {s.student_id}  grade {s.grade}  {s.interaction_count} turns  "
            f"{s.first_timestamp} .. {s.last_timestamp}  {s.topic}"
        )
    out(
        "file order        "
        + (
            "already canonical (student_id, timestamp, session_id)"
            if report.file_order_is_canonical
            else "not canonical; the importer sorts by (student_id, timestamp, session_id, turn_id)"
        )
    )
    if report.ok:
        out("result            VALID")
    else:
        out(f"result            INVALID ({len(report.errors)} problems)")
        for e in report.errors:
            out(f"  - {e}")


def main(argv: list[str] | None = None, out: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", type=Path, default=DEFAULT_DATASET_PATH)
    args = parser.parse_args(argv)
    out(f"file              {args.path}")
    try:
        loaded = load_dataset(args.path)
    except DatasetLoadError as exc:
        out(f"result            LOAD ERROR\n{exc}")
        return EXIT_LOAD_ERROR
    report = validate_dataset(loaded)
    print_report(report, out)
    return EXIT_OK if report.ok else EXIT_INVALID


if __name__ == "__main__":
    sys.exit(main())
