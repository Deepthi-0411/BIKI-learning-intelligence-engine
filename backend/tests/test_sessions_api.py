"""Students/sessions API, the historical timeline, live session creation and session isolation."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from app.core.errors import ApiError
from app.ingestion.student_dataset_loader import load_dataset
from app.main import create_app
from app.models import Message
from app.services.session_service import get_writable_session
from tests.conftest import settings_for


@pytest.fixture
def api(imported_db: sessionmaker[Session], migrated_db: URL) -> Iterator[TestClient]:
    with TestClient(create_app(settings_for(migrated_db))) as c:
        yield c


def _add_message(factory: sessionmaker[Session], session_id: str, role: str, content: str) -> None:
    with factory() as db:
        db.add(
            Message(
                session_id=session_id,
                role=role,
                content=content,
                mode="learn",
                status="complete" if role == "student" else "answered",
            )
        )
        db.commit()


def test_list_students(api: TestClient) -> None:
    r = api.get("/students")
    assert r.status_code == 200
    body = r.json()
    assert [s["student_id"] for s in body] == ["STU_001", "STU_002", "STU_003", "STU_004", "STU_005"]
    assert all(s["grade"] == 9 and s["is_synthetic"] and s["session_count"] == 2 for s in body)
    assert all(s["display_name"] is None for s in body)  # the dataset supplies no names


def test_student_sessions_are_the_two_imported_ones(api: TestClient) -> None:
    r = api.get("/students/STU_003/sessions")
    assert r.status_code == 200
    sessions = r.json()
    assert [(s["session_id"], s["label"], s["topic"]) for s in sessions] == [
        ("STU_003_S02", "Session 02", "Force and Laws of Motion"),
        ("STU_003_S01", "Session 01", "Motion"),
    ]
    assert all(s["origin"] == "imported" and not s["writable"] and s["item_count"] == 5 for s in sessions)


def test_historical_timeline_is_tutor_student_tutor(api: TestClient) -> None:
    r = api.get("/sessions/STU_003_S02/messages")
    assert r.status_code == 200
    body = r.json()
    items = body["items"]
    assert body["session"]["label"] == "Session 02"
    assert len(items) == 15
    assert [i["kind"] for i in items[:3]] == ["tutor_prompt", "student_response", "tutor_followup"]
    assert [i["role"] for i in items[:3]] == ["tutor", "student", "tutor"]
    assert [i["turn_id"] for i in items] == [t for t in range(1, 6) for _ in range(3)]

    records = [r for r in load_dataset().interactions if r.session_id == "STU_003_S02"]
    for rec, (prompt, answer, followup) in zip(records, zip(*[iter(items)] * 3, strict=True), strict=True):
        assert prompt["content"] == rec.question  # the dataset's `question` is the tutor's prompt
        assert answer["content"] == rec.student_response
        assert answer["self_reported_confidence"] == rec.self_reported_confidence
        assert followup["content"] == rec.tutor_response
        assert prompt["self_reported_confidence"] is None
    assert all(i["origin"] == "imported" for i in items)


def test_create_live_session_starts_empty(api: TestClient) -> None:
    r = api.post("/sessions", json={"student_id": "STU_003", "topic": "Force and Laws of Motion"})
    assert r.status_code == 201, r.text
    s = r.json()
    assert s["session_id"].startswith("STU_003_L")
    assert (s["origin"], s["status"], s["writable"], s["item_count"]) == ("live", "active", True, 0)
    timeline = api.get(f"/sessions/{s['session_id']}/messages").json()
    assert timeline["items"] == []  # no history inherited from the imported sessions

    listed = [x["session_id"] for x in api.get("/students/STU_003/sessions").json()]
    assert listed[0] == s["session_id"]  # most recent first
    assert len(listed) == 3


def test_live_sessions_are_isolated(api: TestClient, imported_db: sessionmaker[Session]) -> None:
    a = api.post("/sessions", json={"student_id": "STU_001"}).json()["session_id"]
    b = api.post("/sessions", json={"student_id": "STU_003"}).json()["session_id"]
    a2 = api.post("/sessions", json={"student_id": "STU_001"}).json()["session_id"]
    _add_message(imported_db, a, "student", "alpha question from STU_001")
    _add_message(imported_db, b, "student", "bravo question from STU_003")
    _add_message(imported_db, b, "tutor", "bravo answer for STU_003")

    a_items = api.get(f"/sessions/{a}/messages").json()["items"]
    b_items = api.get(f"/sessions/{b}/messages").json()["items"]
    assert [i["content"] for i in a_items] == ["alpha question from STU_001"]
    assert [(i["role"], i["content"]) for i in b_items] == [
        ("student", "bravo question from STU_003"),
        ("tutor", "bravo answer for STU_003"),
    ]
    # A second session of the same student does not see the first one's messages.
    assert api.get(f"/sessions/{a2}/messages").json()["items"] == []
    # STU_001's session list never contains STU_003's sessions.
    assert all(s["student_id"] == "STU_001" for s in api.get("/students/STU_001/sessions").json())


def test_owner_mismatch_is_rejected(api: TestClient) -> None:
    r = api.get("/sessions/STU_003_S02/messages", params={"student_id": "STU_001"})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "session_student_mismatch"
    assert "items" not in r.json()
    assert api.get("/sessions/STU_003_S02", params={"student_id": "STU_003"}).status_code == 200
    assert api.get("/sessions/STU_003_S02", params={"student_id": "STU_004"}).status_code == 403


def test_writes_to_imported_sessions_are_refused(imported_db: sessionmaker[Session], api: TestClient) -> None:
    live = api.post("/sessions", json={"student_id": "STU_003"}).json()["session_id"]
    with imported_db() as db:
        with pytest.raises(ApiError) as exc_info:
            get_writable_session(db, "STU_003_S02", "STU_003")
        assert (exc_info.value.status_code, exc_info.value.code) == (409, "session_read_only")
        with pytest.raises(ApiError) as exc_info:
            get_writable_session(db, live, "STU_001")
        assert exc_info.value.status_code == 403
        assert get_writable_session(db, live, "STU_003").session_id == live


@pytest.mark.parametrize(
    ("method", "path", "body", "status", "code"),
    [
        ("get", "/students/STU_999/sessions", None, 404, "student_not_found"),
        ("get", "/students/not-an-id/sessions", None, 422, "validation_error"),
        ("get", "/sessions/STU_003_S09", None, 404, "session_not_found"),
        ("get", "/sessions/STU_003_S09/messages", None, 404, "session_not_found"),
        ("post", "/sessions", {"student_id": "STU_999"}, 404, "student_not_found"),
        ("post", "/sessions", {"student_id": "STU_003", "extra": 1}, 422, "validation_error"),
        ("post", "/sessions", {}, 422, "validation_error"),
        ("get", "/does-not-exist", None, 404, "not_found"),
    ],
)
def test_error_envelope(api: TestClient, method: str, path: str, body, status: int, code: str) -> None:
    r = api.request(method, path, json=body, headers={"X-Request-ID": "req-test-1"})
    assert r.status_code == status, r.text
    err = r.json()["error"]
    assert err["code"] == code
    assert err["request_id"] == "req-test-1"
    assert err["message"]
