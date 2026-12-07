"""Idempotent import of the validated student dataset into PostgreSQL.

Writes three tables in one transaction:

* ``students``: one row per student (grade from the dataset; no invented display names).
* ``sessions``: one row per dataset session, ``origin='imported'`` and ``status='read_only'``.
  ``created_at``/``last_activity_at`` are the session's first/last record timestamps.
* ``assessment_interactions``: every record, all original fields verbatim, plus the dataset
  version and the file's SHA-256.

Re-running is a no-op: rows that already exist with identical values are counted as
``unchanged`` and never rewritten (``imported_at`` keeps its first value). A row that exists with
*different* values is a conflict. The import then aborts and rolls back everything, because the
original data must not be silently overwritten. Nothing here touches ``messages`` or the
knowledge base: historical records stay separate from live conversations and are never embedded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.ingestion.student_dataset_loader import LoadedDataset, sorted_interactions, validate_dataset
from app.models import AssessmentInteraction, LearningSession, Student

ORIGINAL_FIELDS = (
    "student_id",
    "grade",
    "timestamp",
    "topic",
    "question",
    "student_response",
    "tutor_response",
    "self_reported_confidence",
)


class DatasetImportError(Exception):
    """The dataset is invalid, or the database holds conflicting rows. Nothing was written."""


@dataclass
class TableCounts:
    inserted: int = 0
    unchanged: int = 0


@dataclass
class ImportResult:
    dataset_version: str
    sha256: str
    students: TableCounts = field(default_factory=TableCounts)
    sessions: TableCounts = field(default_factory=TableCounts)
    interactions: TableCounts = field(default_factory=TableCounts)


def import_dataset(db: Session, loaded: LoadedDataset) -> ImportResult:
    """Import ``loaded`` and commit. Raises :class:`DatasetImportError` (after rollback) on any problem."""
    report = validate_dataset(loaded)
    if not report.ok:
        raise DatasetImportError("dataset failed validation:\n  - " + "\n  - ".join(report.errors))

    version = loaded.dataset.version
    result = ImportResult(dataset_version=version, sha256=loaded.sha256)
    conflicts: list[str] = []
    records = sorted_interactions(loaded.interactions)

    try:
        # --- students ---
        grades = {r.student_id: r.grade for r in records}
        for student_id, grade in sorted(grades.items()):
            existing = db.get(Student, student_id)
            if existing is None:
                db.add(Student(student_id=student_id, grade=grade, is_synthetic=loaded.dataset.synthetic))
                result.students.inserted += 1
            elif existing.grade != grade:
                conflicts.append(f"students.{student_id}: grade {existing.grade} in DB, {grade} in file")
            else:
                result.students.unchanged += 1
        db.flush()

        # --- sessions ---
        for s in report.sessions:
            existing = db.get(LearningSession, s.session_id)
            first = min(r.timestamp for r in records if r.session_id == s.session_id)
            last = max(r.timestamp for r in records if r.session_id == s.session_id)
            if existing is None:
                db.add(
                    LearningSession(
                        session_id=s.session_id,
                        student_id=s.student_id,
                        origin="imported",
                        status="read_only",
                        topic=s.topic,
                        created_at=first,
                        last_activity_at=last,
                    )
                )
                result.sessions.inserted += 1
                continue
            expected = {
                "student_id": s.student_id,
                "origin": "imported",
                "topic": s.topic,
                "created_at": first,
            }
            diffs = [k for k, v in expected.items() if getattr(existing, k) != v]
            if diffs:
                conflicts.append(f"sessions.{s.session_id}: differs in {diffs}")
            else:
                result.sessions.unchanged += 1
        db.flush()

        # --- interactions ---
        for r in records:
            existing = db.get(AssessmentInteraction, (r.session_id, r.turn_id))
            if existing is None:
                db.add(
                    AssessmentInteraction(
                        session_id=r.session_id,
                        turn_id=r.turn_id,
                        **{f: getattr(r, f) for f in ORIGINAL_FIELDS},
                        dataset_version=version,
                        source_file_sha256=loaded.sha256,
                    )
                )
                result.interactions.inserted += 1
                continue
            diffs = [f for f in ORIGINAL_FIELDS if getattr(existing, f) != getattr(r, f)]
            if existing.dataset_version != version:
                diffs.append("dataset_version")
            if existing.source_file_sha256 != loaded.sha256:
                diffs.append("source_file_sha256")
            if diffs:
                conflicts.append(f"assessment_interactions.({r.session_id}, {r.turn_id}): differs in {diffs}")
            else:
                result.interactions.unchanged += 1

        if conflicts:
            raise DatasetImportError(
                "the database already holds different data for this dataset; nothing was written. "
                "Original records are never overwritten:\n  - " + "\n  - ".join(conflicts)
            )
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return result
