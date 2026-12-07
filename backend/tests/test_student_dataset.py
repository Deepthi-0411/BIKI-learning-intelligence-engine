"""Dataset schema and validation rules. No database needed.

Corrupted copies are written to tmp_path; the original file is checked byte-for-byte afterwards.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.ingestion.student_dataset_loader import (
    DEFAULT_DATASET_PATH,
    DatasetLoadError,
    load_dataset,
    sorted_interactions,
    validate_dataset,
)
from app.schemas.student_interaction import StudentInteraction
from scripts import validate_student_dataset

ORIGINAL_SHA256 = "97239398a37c002d9bcd3bcbbcab629c355be4d696353c9f8ccda1bdf26169d3"


@pytest.fixture(scope="module")
def original() -> dict[str, Any]:
    return json.loads(DEFAULT_DATASET_PATH.read_bytes())


@pytest.fixture
def write_copy(
    tmp_path: Path, original: dict[str, Any]
) -> Callable[[Callable[[dict[str, Any]], None]], Path]:
    def _write(mutate: Callable[[dict[str, Any]], None]) -> Path:
        data = copy.deepcopy(original)
        mutate(data)
        path = tmp_path / "corrupt.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    return _write


def test_supplied_dataset_is_valid_with_expected_counts() -> None:
    loaded = load_dataset()
    report = validate_dataset(loaded)
    assert report.errors == []
    assert loaded.sha256 == ORIGINAL_SHA256
    assert (report.student_count, report.session_count, report.interaction_count) == (5, 10, 50)
    assert set(report.interactions_per_session.values()) == {5}
    assert {s.student_id for s in report.sessions} == {f"STU_00{i}" for i in range(1, 6)}
    assert report.dataset_version == "1.0"


def test_field_semantics_are_preserved() -> None:
    first = load_dataset().interactions[0]
    # `question` is the tutor's prompt; the student's answer is `student_response`.
    assert first.question.startswith("A bicycle moves 60 m east")
    assert first.student_response.startswith("120 m distance")
    assert first.self_reported_confidence == "high"
    assert first.timestamp.utcoffset() is not None
    assert not hasattr(first, "is_correct")  # no invented labels


def test_canonical_order_is_student_timestamp_session_turn() -> None:
    records = sorted_interactions(load_dataset().interactions)
    keys = [(r.student_id, r.timestamp, r.session_id, r.turn_id) for r in records]
    assert keys == sorted(keys)
    # Turn IDs reset per session.
    assert [r.turn_id for r in records[:10]] == [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]


def test_validation_never_modifies_the_original_file() -> None:
    before = hashlib.sha256(DEFAULT_DATASET_PATH.read_bytes()).hexdigest()
    validate_dataset(load_dataset())
    assert validate_student_dataset.main([], out=lambda _: None) == 0
    assert hashlib.sha256(DEFAULT_DATASET_PATH.read_bytes()).hexdigest() == before == ORIGINAL_SHA256


def _drop_last(d: dict[str, Any]) -> None:
    d["interactions"].pop()


def _duplicate_record(d: dict[str, Any]) -> None:
    d["interactions"][1] = copy.deepcopy(d["interactions"][0])


def _reverse_timestamps(d: dict[str, Any]) -> None:
    a, b = d["interactions"][0], d["interactions"][1]
    a["timestamp"], b["timestamp"] = b["timestamp"], a["timestamp"]


def _mix_topics(d: dict[str, Any]) -> None:
    d["interactions"][0]["topic"] = "Force and Laws of Motion"


def _bad_header_count(d: dict[str, Any]) -> None:
    d["total_interactions"] = 51


def _gap_in_turns(d: dict[str, Any]) -> None:
    d["interactions"][4]["turn_id"] = 7


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (_drop_last, "has 4 interactions, expected 5"),
        (_duplicate_record, "exact duplicate (session_id, turn_id) ('STU_001_S01', 1)"),
        (_reverse_timestamps, "is not later than turn 1"),
        (_mix_topics, "mixes topic values"),
        (_bad_header_count, "header total_interactions=51 but the file has 50"),
        (_gap_in_turns, "turn_ids are [1, 2, 3, 4, 7]"),
    ],
    ids=["missing-record", "duplicate", "out-of-order", "mixed-topic", "header-mismatch", "turn-gap"],
)
def test_rule_violations_are_reported(write_copy, mutate, expected: str) -> None:
    path = write_copy(mutate)
    report = validate_dataset(load_dataset(path))
    assert not report.ok
    assert any(expected in e for e in report.errors), report.errors
    assert validate_student_dataset.main(["--path", str(path)], out=lambda _: None) == 1


def _naive_timestamp(d: dict[str, Any]) -> None:
    d["interactions"][0]["timestamp"] = "2026-11-24T11:00:00"


def _bad_confidence(d: dict[str, Any]) -> None:
    d["interactions"][0]["self_reported_confidence"] = "very high"


def _missing_field(d: dict[str, Any]) -> None:
    del d["interactions"][0]["student_response"]


def _extra_label(d: dict[str, Any]) -> None:
    d["interactions"][0]["is_correct"] = True


def _wrong_owner(d: dict[str, Any]) -> None:
    d["interactions"][0]["session_id"] = "STU_002_S01"


def _blank_answer(d: dict[str, Any]) -> None:
    d["interactions"][0]["student_response"] = "   "


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (_naive_timestamp, "timestamp must include a UTC offset"),
        (_bad_confidence, "self_reported_confidence"),
        (_missing_field, "student_response: Field required"),
        (_extra_label, "is_correct: Extra inputs are not permitted"),
        (_wrong_owner, "does not belong to student_id"),
        (_blank_answer, "must not be blank"),
    ],
    ids=["naive-timestamp", "bad-confidence", "missing-field", "invented-label", "wrong-owner", "blank"],
)
def test_schema_violations_fail_loading(write_copy, mutate, expected: str) -> None:
    path = write_copy(mutate)
    with pytest.raises(DatasetLoadError) as exc_info:
        load_dataset(path)
    assert expected in str(exc_info.value)
    assert validate_student_dataset.main(["--path", str(path)], out=lambda _: None) == 2


def test_missing_and_non_json_files(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoadError, match="cannot read"):
        load_dataset(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="not valid JSON"):
        load_dataset(bad)


def test_strict_types_reject_coercion() -> None:
    record = load_dataset().interactions[0].model_dump()
    with pytest.raises(ValidationError):
        StudentInteraction.model_validate({**record, "turn_id": "1"})
    with pytest.raises(ValidationError):
        StudentInteraction.model_validate({**record, "grade": True})
