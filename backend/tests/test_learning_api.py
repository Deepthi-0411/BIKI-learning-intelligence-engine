"""Level 2 end to end against the test database, with a scripted model (mocked, offline).

The scripted model judges each dataset answer as the developer-authored expected-outcomes file
says (evaluation/fixtures/level2_dataset_expected.yaml), so these tests check the pipeline (real
evaluator code, persistence, replay, API), not the model's judgement.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from app.learning.evaluator import AnswerEvaluator
from app.learning.service import LearningService
from app.learning.taxonomy import load_taxonomy
from app.main import create_app
from app.models import AnswerEvaluation, AssessmentInteraction, Message, MisconceptionEvent
from app.services.provider_http import ProviderError
from tests.conftest import settings_for
from tests.learning_fakes import ScriptedTutor, dataset_decider, judgement

TAX = load_taxonomy()


@pytest.fixture
def learning_db(imported_db: sessionmaker[Session]) -> Iterator[sessionmaker[Session]]:
    yield imported_db
    with imported_db() as db:
        db.execute(text("DELETE FROM answer_evaluations"))
        db.commit()


@pytest.fixture
def service(migrated_db: URL) -> LearningService:
    return LearningService(
        TAX, AnswerEvaluator(settings_for(migrated_db), ScriptedTutor(dataset_decider()), TAX)
    )


@pytest.fixture
def app_client(
    learning_db: sessionmaker[Session], migrated_db: URL, service: LearningService
) -> Iterator[TestClient]:
    app = create_app(settings_for(migrated_db))
    app.state.learning_service = service
    with TestClient(app) as c:
        yield c


def process(
    factory: sessionmaker[Session], service: LearningService, students: list[str] | None = None
) -> None:
    with factory() as db:
        q = select(AssessmentInteraction).order_by(
            AssessmentInteraction.student_id, AssessmentInteraction.timestamp
        )
        for ia in db.scalars(q).all():
            if students is None or ia.student_id in students:
                service.evaluate_interaction(db, ia)


def test_historical_learning_state_initialised_from_the_dataset(
    learning_db: sessionmaker[Session], service: LearningService, app_client: TestClient
) -> None:
    process(learning_db, service)
    with learning_db() as db:
        assert db.scalar(select(func.count()).select_from(AnswerEvaluation)) == 50
        before = db.scalar(select(func.count()).select_from(AssessmentInteraction))
    assert before == 50  # the dataset rows are only read

    s3 = app_client.get("/students/STU_003/learning-state").json()
    assert s3["evaluated_answers"] == 10 and s3["unevaluated_imported_answers"] == 0
    mis = {m["code"]: m for m in s3["misconceptions"]}
    force = mis["MC_MOTION_NEEDS_FORCE"]
    assert force["status"] == "confirmed"
    assert [t["turn_label"] for t in force["supporting"]] == ["S01 t5", "S02 t1", "S02 t3"]
    assert {t["session_id"] for t in force["supporting"]} == {"STU_003_S01", "STU_003_S02"}

    s4 = app_client.get("/students/STU_004/learning-state").json()
    disp = next(m for m in s4["misconceptions"] if m["code"] == "MC_DISPLACEMENT_EQUALS_DISTANCE")
    assert disp["status"] == "resolved" and disp["changed"]
    assert [h["status"] for h in disp["history"]] == ["suspected", "resolved"]


def test_same_topic_different_justified_recommendations(
    learning_db: sessionmaker[Session], service: LearningService, app_client: TestClient
) -> None:
    process(learning_db, service, ["STU_003", "STU_004", "STU_005"])
    recs = {}
    for sid in ("STU_003", "STU_004", "STU_005"):
        body = app_client.get(f"/students/{sid}/learning-state").json()
        recs[sid] = next(r for r in body["recommendations"] if r["topic"] == "Force and Laws of Motion")
    assert recs["STU_003"]["activity"] == "revisit_concept"
    refs = recs["STU_003"]["textbook_refs"]  # the test DB has no knowledge chunks, the dev DB does
    assert refs == [] or refs[0]["section"] == "6.4"
    assert recs["STU_004"]["activity"] == "challenge_question"
    assert recs["STU_005"]["activity"] == "clarifying_question"
    assert len({(r["activity"], r["concept_id"]) for r in recs.values()}) == 3
    for r in recs.values():
        assert r["evidence"] and r["rationale"] and r["task_prompt"]


def test_new_live_answer_updates_state_and_recommendation(
    learning_db: sessionmaker[Session], service: LearningService, app_client: TestClient
) -> None:
    process(learning_db, service, ["STU_003"])
    before = app_client.get("/students/STU_003/learning-state").json()
    sid = app_client.post("/sessions", json={"student_id": "STU_003"}).json()["session_id"]
    with learning_db() as db:
        db.add(
            Message(
                session_id=sid,
                role="tutor",
                content="Why does a puck keep sliding when no net force acts? [E1]",
                mode="challenge",
                status="answered",
                diagnostics={"answer": {"awaiting_student_attempt": True, "hint_level": 1}},
            )
        )
        db.commit()
        db.add(
            Message(
                session_id=sid,
                role="student",
                content="Nothing has to push it; with no net force it keeps its velocity.",
                mode="challenge",
                status="complete",
            )
        )
        db.commit()
        mid = db.scalar(
            select(Message.message_id).where(Message.session_id == sid, Message.role == "student")
        )

    service.evaluator.tutor.llm.decide = lambda answer, concept: judgement(  # type: ignore[union-attr]
        "correct", concept_id="force.first_law_inertia", correct=[(answer, "Right, with the reason")]
    )
    r = app_client.post(f"/sessions/{sid}/messages/{mid}/evaluation", json={"student_id": "STU_003"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["created"] and body["evaluation"]["verdict"] == "correct"
    assert body["evaluation"]["question"] == "Why does a puck keep sliding when no net force acts?"
    assert body["evaluation"]["turn_label"].startswith("live")
    after = body["learning_state"]
    assert after["evaluated_answers"] == before["evaluated_answers"] + 1
    force = next(m for m in after["misconceptions"] if m["code"] == "MC_MOTION_NEEDS_FORCE")
    assert force["status"] == "needs_more_evidence"  # confirmed + one explained correct answer
    assert force["history"][-2]["status"] == "confirmed"  # earlier diagnosis kept

    again = app_client.post(f"/sessions/{sid}/messages/{mid}/evaluation", json={"student_id": "STU_003"})
    assert again.status_code == 200 and again.json()["created"] is False


def test_student_histories_are_isolated(
    learning_db: sessionmaker[Session], service: LearningService, app_client: TestClient
) -> None:
    process(learning_db, service, ["STU_003"])
    other = app_client.get("/students/STU_001/learning-state").json()
    assert (
        other["evaluated_answers"] == 0 and other["misconceptions"] == [] and other["recommendations"] == []
    )
    with learning_db() as db:
        assert (
            db.scalar(
                select(func.count())
                .select_from(MisconceptionEvent)
                .where(MisconceptionEvent.student_id != "STU_003")
            )
            == 0
        )

    sid = app_client.post("/sessions", json={"student_id": "STU_003"}).json()["session_id"]
    with learning_db() as db:
        db.add(
            Message(session_id=sid, role="tutor", content="Question?", mode="challenge", status="answered")
        )
        db.commit()
        db.add(
            Message(session_id=sid, role="student", content="Answer.", mode="challenge", status="complete")
        )
        db.commit()
        mid = db.scalar(
            select(Message.message_id).where(Message.session_id == sid, Message.role == "student")
        )
    r = app_client.post(f"/sessions/{sid}/messages/{mid}/evaluation", json={"student_id": "STU_001"})
    assert r.status_code == 403


def test_reprocessing_the_history_adds_nothing(
    learning_db: sessionmaker[Session], service: LearningService
) -> None:
    process(learning_db, service, ["STU_004"])
    with learning_db() as db:
        counts = [
            db.scalar(text(f"SELECT count(*) FROM {t}"))  # noqa: S608 (fixed names)
            for t in (
                "answer_evaluations",
                "misconception_events",
                "learning_state_snapshots",
                "recommendations",
            )
        ]
        service.rebuild(db, "STU_004")
        db.commit()
    calls = len(service.evaluator.tutor.llm.calls)  # type: ignore[union-attr]
    process(learning_db, service, ["STU_004"])
    with learning_db() as db:
        again = [
            db.scalar(text(f"SELECT count(*) FROM {t}"))  # noqa: S608 (fixed names)
            for t in (
                "answer_evaluations",
                "misconception_events",
                "learning_state_snapshots",
                "recommendations",
            )
        ]
    assert again == counts and len(service.evaluator.tutor.llm.calls) == calls  # type: ignore[union-attr]


def test_provider_failure_stores_nothing_and_returns_503(
    learning_db: sessionmaker[Session], service: LearningService, app_client: TestClient
) -> None:
    sid = app_client.post("/sessions", json={"student_id": "STU_002"}).json()["session_id"]
    with learning_db() as db:
        db.add(
            Message(session_id=sid, role="tutor", content="Question?", mode="challenge", status="answered")
        )
        db.commit()
        db.add(Message(session_id=sid, role="student", content="Zero.", mode="challenge", status="complete"))
        db.commit()
        mid = db.scalar(
            select(Message.message_id).where(Message.session_id == sid, Message.role == "student")
        )
    service.evaluator.tutor.llm.fail_with = ProviderError("rate_limited", "slow down")  # type: ignore[union-attr]
    r = app_client.post(f"/sessions/{sid}/messages/{mid}/evaluation", json={"student_id": "STU_002"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "evaluation_rate_limited"
    with learning_db() as db:
        assert db.scalar(select(func.count()).select_from(AnswerEvaluation)) == 0


def test_message_without_a_tutor_question_is_rejected(
    learning_db: sessionmaker[Session], app_client: TestClient
) -> None:
    sid = app_client.post("/sessions", json={"student_id": "STU_002"}).json()["session_id"]
    with learning_db() as db:
        db.add(Message(session_id=sid, role="student", content="Hello", mode="challenge", status="complete"))
        db.commit()
        mid = db.scalar(select(Message.message_id).where(Message.session_id == sid))
    r = app_client.post(f"/sessions/{sid}/messages/{mid}/evaluation", json={"student_id": "STU_002"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_question"


def test_report_is_evidence_linked(
    learning_db: sessionmaker[Session], service: LearningService, app_client: TestClient
) -> None:
    process(learning_db, service, ["STU_004"])
    rep = app_client.get("/students/STU_004/learning-report").json()
    assert rep["answers_evaluated"] == 10
    assert [p["label"] for p in rep["progression"]] == ["Session 01", "Session 02"]
    assert rep["resolved_misconceptions"][0]["code"] == "MC_DISPLACEMENT_EQUALS_DISTANCE"
    assert rep["changes"] and all(c["evidence"] for c in rep["changes"])
    assert all(p["count"] == len(p["evidence"]) for p in rep["patterns"])
    assert rep["limitations"]


def test_reads_work_without_a_model_key(learning_db: sessionmaker[Session], migrated_db: URL) -> None:
    with TestClient(create_app(settings_for(migrated_db))) as c:
        assert c.get("/students/STU_001/learning-state").status_code == 200
        assert c.get("/students/STU_999/learning-state").status_code == 404
        sid = c.post("/sessions", json={"student_id": "STU_001"}).json()["session_id"]
        r = c.post(
            f"/sessions/{sid}/messages/00000000-0000-0000-0000-000000000000/evaluation",
            json={"student_id": "STU_001"},
        )
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_not_configured"


def test_help_requests_are_not_evaluated_as_answers() -> None:
    """Found live: the old "Show the answer" button's text was stored as an insufficient answer."""
    from app.learning.service import is_help_request

    for message in ("Can I have a hint, please?", "Show me the answer, please.", "I need a hint", "hint"):
        assert is_help_request(message), message
    for message in ("I don't know", "The answer is zero", "Hint: the forces are equal", "4 m/s2 from 12/3"):
        assert not is_help_request(message), message


def test_help_request_is_refused_and_never_counts(
    learning_db: sessionmaker[Session], service: LearningService, app_client: TestClient
) -> None:
    process(learning_db, service, ["STU_004"])
    before = app_client.get("/students/STU_004/learning-state").json()
    sid = app_client.post("/sessions", json={"student_id": "STU_004"}).json()["session_id"]
    with learning_db() as db:
        question = "What is F if m doubles?"
        db.add(Message(session_id=sid, role="tutor", content=question, mode="challenge", status="answered"))
        db.commit()
        request = "Show me the answer, please."
        db.add(Message(session_id=sid, role="student", content=request, mode="challenge", status="complete"))
        db.commit()
        mid = db.scalar(
            select(Message.message_id).where(Message.session_id == sid, Message.role == "student")
        )
    r = app_client.post(f"/sessions/{sid}/messages/{mid}/evaluation", json={"student_id": "STU_004"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "not_an_attempt"
    after = app_client.get("/students/STU_004/learning-state").json()
    assert after["evaluated_answers"] == before["evaluated_answers"]
    assert after["recommendations"] == before["recommendations"]
