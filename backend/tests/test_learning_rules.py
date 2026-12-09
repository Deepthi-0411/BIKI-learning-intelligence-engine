# ruff: noqa: RUF001  (dataset answers use the minus and multiplication signs; tests quote them exactly)
"""Level 2 rules without a database: the evaluator's server checks, the numeric check, and the
misconception / learning-state / recommendation replay. Scenario names follow the milestone brief.
Mocked model output only; real-model behaviour is measured by evaluation/run_level2_eval.py.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
import yaml

from app.learning.evaluator import ModelEvaluation, check_output
from app.learning.taxonomy import load_taxonomy, numeric_check
from app.learning.tracker import Fact, replay, summary
from tests.learning_fakes import CHUNK, judgement

TAX = load_taxonomy()
Q_BIKE = TAX.items[0].question  # distance and displacement (numeric)
Q_SCOOTER = TAX.items[2].question  # average acceleration 2 m/s²
Q_CART = TAX.items[6].question  # a = F/m = 4 m/s²
Q_ROCKET = TAX.items[8].question
Q_COLLISION = TAX.items[9].question


def check(answer: str, question: str, raw: dict, concept_hint: str | None = "auto"):
    item = TAX.item_for(question)
    hint = (
        item.concept
        if concept_hint == "auto" and item
        else (None if concept_hint == "auto" else concept_hint)
    )
    return check_output(
        ModelEvaluation.model_validate(raw),
        answer=answer,
        evidence_map={"E1": CHUNK},
        taxonomy=TAX,
        concept_hint=hint,
        numeric=numeric_check(item, answer),
    )


# ---------------------------------------------------------------------------- evaluation


def test_completely_correct_answer() -> None:
    a = "120 m distance, zero displacement because it returns to the starting point."
    c = check(
        a,
        Q_BIKE,
        judgement("correct", concept_id="motion.distance_displacement", correct=[(a, "Both right")]),
    )
    assert (c.verdict, c.reasoning, c.error_type, c.misconception_code) == ("correct", "sound", "none", None)
    assert c.evidence[0]["chunk_id"] == CHUNK.chunk_id and not c.warnings


def test_partially_correct_answer() -> None:
    a = "4 m/s². A heavier cart accelerates more."
    raw = judgement(
        "partially_correct",
        "flawed",
        concept_id="force.second_law",
        correct=[("4 m/s²", "Right value")],
        incorrect=[("A heavier cart accelerates more", "Mass reduces acceleration", "misconception")],
        code="MC_HEAVIER_ACCELERATES_MORE",
    )
    c = check(a, Q_CART, raw)
    assert c.verdict == "partially_correct" and c.misconception_code == "MC_HEAVIER_ACCELERATES_MORE"


def test_incorrect_answer_keeps_quoted_misconception() -> None:
    a = "It cannot accelerate in a vacuum because there is no air to push against."
    raw = judgement(
        "incorrect",
        "flawed",
        concept_id="force.third_law",
        incorrect=[("no air to push against", "Exhaust provides the reaction", "misconception")],
        code="MC_ROCKET_NEEDS_AIR",
    )
    c = check(a, Q_ROCKET, raw)
    assert (c.verdict, c.error_type, c.misconception_code) == (
        "incorrect",
        "misconception",
        "MC_ROCKET_NEEDS_AIR",
    )


def test_correct_answer_with_flawed_reasoning() -> None:
    a = (
        "The combined mass is 5 kg and momentum is 10 kg m/s, so I get 2 m/s. "
        "But I think some speed disappears because momentum is lost."
    )
    raw = judgement(
        "correct_flawed_reasoning",
        "flawed",
        concept_id="force.momentum_conservation",
        correct=[("so I get 2 m/s", "Right value")],
        incorrect=[("momentum is lost", "Momentum is conserved", "misconception")],
        code="MC_MOMENTUM_NOT_CONSERVED",
    )
    c = check(a, Q_COLLISION, raw)
    assert c.verdict == "correct_flawed_reasoning" and c.misconception_code == "MC_MOMENTUM_NOT_CONSERVED"
    # Without a quoted error the server will not keep "flawed reasoning".
    raw2 = judgement("correct_flawed_reasoning", "flawed", concept_id="force.momentum_conservation")
    assert check(a, Q_COLLISION, raw2).verdict == "correct"


def test_ambiguous_answer_gets_follow_up_and_uncertainty() -> None:
    a = "It keeps moving, because that is Newton's first law. I thought the force might still be in the puck."
    raw = judgement("correct", "absent", correct=[("It keeps moving", "Right outcome")], uncertainty="high")
    c = check(a, TAX.items[5].question, raw)
    assert c.verdict == "correct" and c.uncertainty == "high"
    assert c.follow_up_question and "follow_up_added_by_server" in c.warnings


def test_insufficient_evidence_gets_explicit_state_and_question() -> None:
    a = "Action reaction. It pushes something but I do not know what in a vacuum."
    c = check(a, Q_ROCKET, judgement("insufficient_evidence", "absent", concept_id="force.third_law"))
    assert c.verdict == "insufficient_evidence" and c.error_type == "missing_evidence"
    assert c.follow_up_question and c.misconception_code is None


def test_incorrect_without_quoted_error_becomes_insufficient() -> None:
    a = "Something about forces."
    c = check(a, Q_ROCKET, judgement("incorrect", "absent", concept_id="force.third_law"))
    assert c.verdict == "insufficient_evidence"


def test_short_correct_answer_is_not_marked_down() -> None:
    a = "4 m/s² from 12/3."
    c = check(
        a,
        Q_CART,
        judgement("correct", "absent", concept_id="force.second_law", correct=[("4 m/s²", "Right")]),
    )
    assert c.verdict == "correct" and c.reasoning == "absent" and c.follow_up_question


def test_numerical_error_without_misconception() -> None:
    a = "I divided 10 by 4 and got 2.5 m/s²."
    raw = judgement(
        "partially_correct",
        "sound",
        concept_id="motion.acceleration",
        incorrect=[("10 by 4", "Use the change in velocity, 10 - 2", "numerical_error")],
    )
    c = check(a, Q_SCOOTER, raw)
    assert c.error_type == "numerical_error" and c.misconception_code is None


def test_corrected_slip_keeps_a_correct_verdict() -> None:
    a = "I first got 2.5; now I think (10 − 2)/4 = 2 m/s²."
    raw = judgement(
        "correct",
        "sound",
        concept_id="motion.acceleration",
        incorrect=[("I first got 2.5", "Corrected slip", "numerical_error")],
    )
    c = check(a, Q_SCOOTER, raw)
    assert c.verdict == "correct" and c.error_type == "numerical_error"


def test_fabricated_quote_unknown_evidence_and_unsupported_code_are_removed() -> None:
    a = "Both are 120 m because the bicycle travelled all that way."
    raw = judgement(
        "incorrect",
        "flawed",
        concept_id="motion.distance_displacement",
        incorrect=[("displacement is a vector so it is 120 m", "invented", "misconception")],
        code="MC_DISPLACEMENT_EQUALS_DISTANCE",
        evidence_ids=["E1", "E9"],
    )
    c = check(a, Q_BIKE, raw)
    assert c.incorrect_points == [] and c.misconception_code is None
    assert c.verdict == "insufficient_evidence"
    assert [e["chunk_id"] for e in c.evidence] == [CHUNK.chunk_id]
    assert any(w.startswith("unknown_evidence_id") for w in c.warnings)


def test_numeric_mismatch_downgrades_a_correct_verdict() -> None:
    a = "120 m distance and 120 m displacement."
    c = check(a, Q_BIKE, judgement("correct", concept_id="motion.distance_displacement", correct=[(a, "?")]))
    assert c.verdict == "partially_correct" and any(w.startswith("numeric_mismatch") for w in c.warnings)


def test_model_concept_is_used_for_unknown_questions() -> None:
    a = "Because there is no net force."
    raw = judgement("correct", concept_id="force.first_law_inertia", correct=[(a, "ok")])
    c = check(a, "Why does a hockey puck keep sliding on ice?", raw, concept_hint=None)
    assert c.concept_id == "force.first_law_inertia" and c.concept_source == "model"


@pytest.mark.parametrize(
    ("answer", "question", "outcome"),
    [
        ("120 m distance, zero displacement", Q_BIKE, "match"),
        ("Both are 120 m", Q_BIKE, "mismatch"),
        ("2 m/s; 2×5 + 3×0 = 5×v", Q_COLLISION, "match"),
        ("It shares the speed", Q_COLLISION, "no_number"),
        ("anything", Q_ROCKET, "not_applicable"),
    ],
)
def test_numeric_check(answer: str, question: str, outcome: str) -> None:
    assert numeric_check(TAX.item_for(question), answer).outcome == outcome


def test_taxonomy_maps_all_ten_dataset_prompts() -> None:
    from app.ingestion.student_dataset_loader import load_dataset

    questions = {r.question for r in load_dataset().interactions}
    assert len(questions) == 10 and all(TAX.item_for(q) for q in questions)


# ---------------------------------------------------------------------------- replay

T0 = datetime(2026, 10, 1, 9, tzinfo=UTC)


def fact(
    i: int,
    label: str,
    concept: str,
    verdict: str,
    reasoning: str = "sound",
    error: str = "none",
    code: str | None = None,
    confidence: str | None = "medium",
) -> Fact:
    return Fact(
        f"e{i:02d}", T0 + timedelta(minutes=i), label, concept, verdict, reasoning, error, code, confidence
    )


def wrong(i: int, label: str, concept: str, code: str, confidence: str = "high") -> Fact:
    return fact(i, label, concept, "incorrect", "flawed", "misconception", code, confidence)


def test_one_incorrect_answer_is_only_suspected() -> None:
    r = replay([wrong(1, "S01 t1", "motion.distance_displacement", "MC_DISPLACEMENT_EQUALS_DISTANCE")], TAX)
    assert summary(r)["misconceptions"] == {"MC_DISPLACEMENT_EQUALS_DISTANCE": "suspected"}


def test_misconception_supported_by_multiple_interactions_across_sessions() -> None:
    facts = [
        wrong(1, "S01 t5", "motion.acceleration", "MC_MOTION_NEEDS_FORCE"),
        wrong(2, "S02 t1", "force.first_law_inertia", "MC_MOTION_NEEDS_FORCE"),
        wrong(3, "S02 t3", "force.first_law_inertia", "MC_MOTION_NEEDS_FORCE"),
    ]
    r = replay(facts, TAX)
    assert r.code_status["MC_MOTION_NEEDS_FORCE"].status == "confirmed"
    confirm = next(m for m in r.misconceptions if m.status == "confirmed")
    assert confirm.supporting == ["e01", "e02"] and "S01 t5, S02 t1" in confirm.rule
    assert r.concept_state["force.first_law_inertia"].state == "emerging"


def test_suspected_misconception_subsequently_resolved() -> None:
    facts = [
        wrong(1, "S01 t1", "motion.distance_displacement", "MC_DISPLACEMENT_EQUALS_DISTANCE", "low"),
        fact(2, "S01 t2", "motion.speed_velocity", "correct"),
    ]
    r = replay(facts, TAX)
    statuses = [(m.previous_status, m.status) for m in r.misconceptions]
    assert statuses == [(None, "suspected"), ("suspected", "resolved")]
    assert r.concept_state["motion.distance_displacement"].state == "developing"  # revised, history kept


def test_later_answers_revise_a_confirmed_diagnosis_without_losing_history() -> None:
    facts = [
        wrong(1, "S01 t5", "motion.acceleration", "MC_MOTION_NEEDS_FORCE"),
        wrong(2, "S02 t1", "force.first_law_inertia", "MC_MOTION_NEEDS_FORCE"),
        fact(3, "live 1", "force.first_law_inertia", "correct"),
        fact(4, "live 2", "force.first_law_inertia", "correct"),
    ]
    r = replay(facts, TAX)
    trail = [m.status for m in r.misconceptions]
    assert trail == ["suspected", "confirmed", "needs_more_evidence", "resolved"]
    assert r.misconceptions[-1].supporting == ["e01", "e02"]  # the original evidence is still named
    assert r.misconceptions[-1].counter == ["e03", "e04"]


def test_unexplained_answer_cannot_resolve_a_suspicion() -> None:
    facts = [
        wrong(1, "S02 t1", "force.first_law_inertia", "MC_MOTION_NEEDS_FORCE"),
        fact(2, "S02 t3", "force.first_law_inertia", "correct", "absent"),
    ]
    r = replay(facts, TAX)
    assert r.code_status["MC_MOTION_NEEDS_FORCE"].status == "needs_more_evidence"


def test_numerical_error_without_misconception_recommends_calculation_practice() -> None:
    facts = [
        fact(1, "S01 t1", "motion.distance_displacement", "correct"),
        fact(2, "S01 t3", "motion.acceleration", "correct", "sound", "numerical_error"),
    ]
    r = replay(facts, TAX)
    assert r.misconceptions == []
    assert r.recommendations[-1].activity == "numerical_problem"
    assert r.recommendations[-1].concept_id == "motion.acceleration"


def _profile(kind: str) -> list[Fact]:
    """Two learners on Force and Laws of Motion: A explains well but slips on numbers, B computes
    right but holds the 'motion needs force' idea (the brief's illustration, built as data)."""
    if kind == "A":
        return [
            fact(1, "S02 t1", "force.first_law_inertia", "correct"),
            fact(2, "S02 t2", "force.second_law", "partially_correct", "sound", "numerical_error"),
            fact(3, "S02 t5", "force.momentum_conservation", "partially_correct", "sound", "numerical_error"),
        ]
    return [
        wrong(1, "S02 t1", "force.first_law_inertia", "MC_MOTION_NEEDS_FORCE"),
        fact(2, "S02 t2", "force.second_law", "correct", "absent"),
        wrong(3, "S02 t3", "force.first_law_inertia", "MC_MOTION_NEEDS_FORCE"),
    ]


def test_different_recommendations_for_two_students_on_the_same_topic() -> None:
    a = replay(_profile("A"), TAX).recommendations[-1]
    b = replay(_profile("B"), TAX).recommendations[-1]
    assert a.topic == b.topic == "Force and Laws of Motion"
    assert (a.activity, b.activity) == ("numerical_problem", "revisit_concept")
    assert b.concept_id == "force.first_law_inertia" and "S02 t1, S02 t3" in b.rationale


def test_recommendation_changes_after_new_evidence() -> None:
    facts = [wrong(1, "S02 t1", "force.first_law_inertia", "MC_MOTION_NEEDS_FORCE")]
    first = replay(facts, TAX).recommendations[-1]
    facts.append(fact(2, "live 1", "force.first_law_inertia", "correct"))
    second = replay(facts, TAX).recommendations[-1]
    assert first.activity == "clarifying_question"
    assert second.activity == "challenge_question" and second.evidence


def test_confidence_alone_does_not_change_the_recommendation() -> None:
    def run(conf: str) -> str:
        facts = [wrong(1, "S02 t1", "force.first_law_inertia", "MC_MOTION_NEEDS_FORCE", conf)]
        return replay(facts, TAX).recommendations[-1].activity

    assert run("high") == run("low") == "clarifying_question"


def test_replay_is_deterministic() -> None:
    facts = _profile("B")
    one, two = replay(facts, TAX), replay(list(reversed(facts)), TAX)
    assert [m.status for m in one.misconceptions] == [m.status for m in two.misconceptions]
    assert [s.state for s in one.states] == [s.state for s in two.states]


def test_level2_offline_benchmark_cases() -> None:
    """The deterministic cases in evaluation/level2_cases.yaml (M1, M2, R1, R2) pass."""
    from evaluation.run_level2_eval import CASES, run_misconception, run_recommendation

    spec = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    run = {"misconception": run_misconception, "recommendation": run_recommendation}
    results = {c["id"]: run[c["kind"]](c, TAX)["passed"] for c in spec["cases"] if c["kind"] in run}
    assert len(results) == 4
    assert all(results.values()), results
