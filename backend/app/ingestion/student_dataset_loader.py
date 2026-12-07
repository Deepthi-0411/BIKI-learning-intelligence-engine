"""Load and validate the supplied student interaction dataset.

The file is read as bytes and never written. Validation happens in two layers:

1. Record and header shape: Pydantic (``app.schemas.student_interaction``).
2. Whole-dataset rules (this module): the header's declared counts match the records, the
   assessment's expected counts hold (5 students, 10 sessions, 50 interactions, 5 per session),
   there are no duplicates, turn IDs run 1..n in each session, timestamps increase with the turn
   ID, and every session has one student, one grade and one topic.

Turn IDs reset in every session, so the canonical order is (student_id, timestamp, session_id,
turn_id), as the dataset's own description says.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

from pydantic import ValidationError

from app.core.config import REPO_ROOT
from app.schemas.student_interaction import StudentInteraction, StudentInteractionDataset

DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "reference" / "02_Student_Interactions.json"

# What the assessment brief says the supplied file contains. The header's own counts are checked too.
EXPECTED_STUDENTS = 5
EXPECTED_SESSIONS = 10
EXPECTED_INTERACTIONS = 50
EXPECTED_INTERACTIONS_PER_SESSION = 5


class DatasetLoadError(Exception):
    """The file is missing, is not JSON, or does not match the schema."""


@dataclass(frozen=True)
class LoadedDataset:
    path: Path
    sha256: str
    dataset: StudentInteractionDataset

    @property
    def interactions(self) -> list[StudentInteraction]:
        return self.dataset.interactions


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    student_id: str
    grade: int
    topic: str
    interaction_count: int
    first_timestamp: str
    last_timestamp: str


@dataclass
class ValidationReport:
    sha256: str
    dataset_version: str
    student_count: int = 0
    session_count: int = 0
    interaction_count: int = 0
    interactions_per_session: dict[str, int] = field(default_factory=dict)
    sessions: list[SessionSummary] = field(default_factory=list)
    file_order_is_canonical: bool = True
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> LoadedDataset:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DatasetLoadError(f"cannot read {path}: {type(exc).__name__}: {exc.strerror or exc}") from exc
    try:
        json.loads(raw)
    except json.JSONDecodeError as exc:
        raise DatasetLoadError(f"{path.name} is not valid JSON: {exc}") from exc
    try:
        dataset = StudentInteractionDataset.model_validate_json(raw)
    except ValidationError as exc:
        lines = [f"{path.name} does not match the expected schema ({exc.error_count()} errors):"]
        for err in exc.errors(include_url=False, include_input=False):
            loc = ".".join(str(p) for p in err["loc"])
            lines.append(f"  {loc}: {err['msg']}")
        raise DatasetLoadError("\n".join(lines)) from exc
    return LoadedDataset(path=path, sha256=hashlib.sha256(raw).hexdigest(), dataset=dataset)


def canonical_sort_key(r: StudentInteraction) -> tuple[str, object, str, int]:
    return (r.student_id, r.timestamp, r.session_id, r.turn_id)


def sorted_interactions(records: list[StudentInteraction]) -> list[StudentInteraction]:
    return sorted(records, key=canonical_sort_key)


def validate_dataset(loaded: LoadedDataset) -> ValidationReport:
    ds = loaded.dataset
    records = ds.interactions
    report = ValidationReport(sha256=loaded.sha256, dataset_version=ds.version)
    errors = report.errors

    by_session: dict[str, list[StudentInteraction]] = defaultdict(list)
    for r in records:
        by_session[r.session_id].append(r)
    students = {r.student_id for r in records}

    report.student_count = len(students)
    report.session_count = len(by_session)
    report.interaction_count = len(records)
    report.interactions_per_session = {sid: len(rs) for sid, rs in sorted(by_session.items())}
    report.file_order_is_canonical = records == sorted_interactions(records)

    # --- counts: the header must describe the records, and the records must match the brief ---
    for label, declared, actual in (
        ("student_count", ds.student_count, report.student_count),
        ("total_interactions", ds.total_interactions, report.interaction_count),
    ):
        if declared != actual:
            errors.append(f"header {label}={declared} but the file has {actual}")
    per_student: dict[str, int] = defaultdict(int)
    for r in records:
        per_student[r.student_id] += 1
    for sid, n in sorted(per_student.items()):
        if n != ds.interactions_per_student:
            errors.append(
                f"{sid} has {n} interactions; header interactions_per_student={ds.interactions_per_student}"
            )

    for label, expected, actual in (
        ("students", EXPECTED_STUDENTS, report.student_count),
        ("sessions", EXPECTED_SESSIONS, report.session_count),
        ("interactions", EXPECTED_INTERACTIONS, report.interaction_count),
    ):
        if expected != actual:
            errors.append(f"expected {expected} {label}, found {actual}")
    for sid, n in report.interactions_per_session.items():
        if n != EXPECTED_INTERACTIONS_PER_SESSION:
            errors.append(f"session {sid} has {n} interactions, expected {EXPECTED_INTERACTIONS_PER_SESSION}")

    # --- duplicates ---
    # (session_id, turn_id) is the record's identity and the table's primary key.
    seen_keys: dict[tuple[str, int], int] = {}
    for index, r in enumerate(records):
        key = (r.session_id, r.turn_id)
        if key in seen_keys:
            first = seen_keys[key]
            kind = "exact duplicate" if records[first] == r else "conflicting duplicate"
            errors.append(f"{kind} (session_id, turn_id) {key} at records {first} and {index}")
        else:
            seen_keys[key] = index

    # --- per-session consistency and chronology ---
    for sid, rs in sorted(by_session.items()):
        ordered = sorted(rs, key=lambda r: r.turn_id)
        turn_ids = [r.turn_id for r in ordered]
        if turn_ids != list(range(1, len(ordered) + 1)) and len(set(turn_ids)) == len(turn_ids):
            errors.append(f"session {sid} turn_ids are {turn_ids}, expected 1..{len(ordered)}")
        for prev, cur in pairwise(ordered):
            if cur.turn_id != prev.turn_id and cur.timestamp <= prev.timestamp:
                errors.append(
                    f"session {sid}: turn {cur.turn_id} ({cur.timestamp.isoformat()}) is not later "
                    f"than turn {prev.turn_id} ({prev.timestamp.isoformat()})"
                )
        for attr in ("student_id", "grade", "topic"):
            values = sorted({str(getattr(r, attr)) for r in rs})
            if len(values) > 1:
                errors.append(f"session {sid} mixes {attr} values {values}")
        report.sessions.append(
            SessionSummary(
                session_id=sid,
                student_id=ordered[0].student_id,
                grade=ordered[0].grade,
                topic=ordered[0].topic,
                interaction_count=len(ordered),
                first_timestamp=min(r.timestamp for r in ordered).isoformat(),
                last_timestamp=max(r.timestamp for r in ordered).isoformat(),
            )
        )

    # A student's grade must be the same in all their sessions.
    grades: dict[str, set[int]] = defaultdict(set)
    for r in records:
        grades[r.student_id].add(r.grade)
    for sid, gs in sorted(grades.items()):
        if len(gs) > 1:
            errors.append(f"student {sid} has more than one grade: {sorted(gs)}")

    return report
