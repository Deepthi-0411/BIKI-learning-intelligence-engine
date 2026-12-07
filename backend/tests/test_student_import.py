"""Import into the isolated test database: counts, verbatim fields, idempotency, conflict safety."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from app.ingestion.student_dataset_importer import DatasetImportError, import_dataset
from app.ingestion.student_dataset_loader import load_dataset
from app.models import AssessmentInteraction, KnowledgeChunk, LearningSession, Message, Student
from scripts import import_student_dataset
from tests.conftest import settings_for


def _snapshot(db: Session) -> dict[str, object]:
    return {
        "students": db.scalar(select(func.count()).select_from(Student)),
        "imported_sessions": db.scalar(
            select(func.count()).select_from(LearningSession).where(LearningSession.origin == "imported")
        ),
        "interactions": db.scalar(select(func.count()).select_from(AssessmentInteraction)),
        # Fingerprint of every column of every row, so "unchanged" means unchanged.
        "rows": db.execute(
            text(
                "SELECT md5(string_agg(t::text, '|' ORDER BY session_id, turn_id)) "
                "FROM assessment_interactions t"
            )
        ).scalar(),
    }


def test_import_creates_expected_rows(imported_db: sessionmaker[Session]) -> None:
    with imported_db() as db:
        snap = _snapshot(db)
        assert (snap["students"], snap["imported_sessions"], snap["interactions"]) == (5, 10, 50)
        sessions = db.scalars(select(LearningSession).where(LearningSession.origin == "imported")).all()
        assert {s.status for s in sessions} == {"read_only"}
        per_session = dict(
            db.execute(
                select(AssessmentInteraction.session_id, func.count()).group_by(
                    AssessmentInteraction.session_id
                )
            ).all()
        )
        assert set(per_session.values()) == {5} and len(per_session) == 10


def test_original_fields_are_stored_verbatim(imported_db: sessionmaker[Session]) -> None:
    loaded = load_dataset()
    with imported_db() as db:
        for r in loaded.interactions:
            row = db.get(AssessmentInteraction, (r.session_id, r.turn_id))
            assert row is not None
            assert (row.student_id, row.grade, row.topic) == (r.student_id, r.grade, r.topic)
            assert (row.question, row.student_response, row.tutor_response) == (
                r.question,
                r.student_response,
                r.tutor_response,
            )
            assert row.timestamp == r.timestamp  # same instant; offset normalised by timestamptz
            assert row.self_reported_confidence == r.self_reported_confidence
            assert row.dataset_version == "1.0"
            assert row.source_file_sha256 == loaded.sha256


def test_reimport_is_a_no_op(imported_db: sessionmaker[Session]) -> None:
    with imported_db() as db:
        before = _snapshot(db)
        imported_at_before = db.scalar(select(func.max(AssessmentInteraction.imported_at)))
    with imported_db() as db:
        result = import_dataset(db, load_dataset())
    assert (result.students.inserted, result.sessions.inserted, result.interactions.inserted) == (0, 0, 0)
    assert (result.students.unchanged, result.sessions.unchanged, result.interactions.unchanged) == (
        5,
        10,
        50,
    )
    with imported_db() as db:
        assert _snapshot(db) == before
        assert db.scalar(select(func.max(AssessmentInteraction.imported_at))) == imported_at_before


def test_conflicting_row_aborts_without_writing(imported_db: sessionmaker[Session]) -> None:
    key = ("STU_003_S02", 3)
    with imported_db() as db:
        original = db.get(AssessmentInteraction, key).student_response
        db.execute(
            update(AssessmentInteraction)
            .where(AssessmentInteraction.session_id == key[0], AssessmentInteraction.turn_id == key[1])
            .values(student_response="tampered")
        )
        db.execute(text("DELETE FROM students WHERE student_id = 'STU_005'"))  # cascade: its sessions/rows
        db.commit()
    try:
        expected = r"\(STU_003_S02, 3\): differs in \['student_response'\]"
        with imported_db() as db, pytest.raises(DatasetImportError, match=expected):
            import_dataset(db, load_dataset())
        with imported_db() as db:
            # Rolled back: the tampered row stays as it was and STU_005 was not re-inserted.
            assert db.get(AssessmentInteraction, key).student_response == "tampered"
            assert db.get(Student, "STU_005") is None
    finally:
        with imported_db() as db:
            db.execute(
                update(AssessmentInteraction)
                .where(AssessmentInteraction.session_id == key[0], AssessmentInteraction.turn_id == key[1])
                .values(student_response=original)
            )
            db.commit()
            import_dataset(db, load_dataset())


def test_import_does_not_touch_messages_or_knowledge_base(imported_db: sessionmaker[Session]) -> None:
    with imported_db() as db:
        assert db.scalar(select(func.count()).select_from(KnowledgeChunk)) == 0
        imported_ids = select(LearningSession.session_id).where(LearningSession.origin == "imported")
        assert (
            db.scalar(select(func.count()).select_from(Message).where(Message.session_id.in_(imported_ids)))
            == 0
        )


def test_import_script_reports_unchanged_on_rerun(imported_db, migrated_db) -> None:
    lines: list[str] = []
    assert import_student_dataset.main([], out=lines.append, settings=settings_for(migrated_db)) == 0
    output = "\n".join(lines)
    assert "assessment_interactions  inserted   0   unchanged  50" in output
    assert "***" in output  # password hidden in the printed URL


def test_import_script_refuses_invalid_file(tmp_path, migrated_db) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"interactions": []}', encoding="utf-8")
    assert (
        import_student_dataset.main(
            ["--path", str(bad)], out=lambda _: None, settings=settings_for(migrated_db)
        )
        == 2
    )
