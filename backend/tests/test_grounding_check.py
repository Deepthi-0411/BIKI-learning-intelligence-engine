"""Precision and mode checks (app.services.grounding_check) and the NCERT-aware concept query.

The checks are warnings over the validated answer; the cases are the failures measured live on
2026-12-08 (m6_chat_demo_20261208T150614Z) and their corrected forms. MOCKED Gemini.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.retrieval.retriever import RetrievedChunk
from app.schemas.tutor import ResolvedCitation
from app.services.citation_validator import resolve
from app.services.grounding_check import check_grounding
from tests.fakes import GenResponse
from tests.test_tutor import SETTINGS, _ask, _chunk, _llm_json, _service, fake_retrieval

NCERT_LAW = _chunk(4, 0.70, "Newton's first law of motion: an object at rest remains at rest ...")
NASA_INERTIA = _chunk(
    9, 0.72, "Inertia examples involving aerospace vehicles.", category="supplementary_nasa"
)
ISRO_CE20 = _chunk(8, 0.70, "The CE20 cryogenic engine was ignited in vacuum.", category="supplementary_isro")
NCERT_EQUATION = _chunk(3, 0.71, "The first equation of motion is v = u + at (4.4a). Also F = ma.")
NCERT_LAW_IN_WORDS = _chunk(
    7,
    0.72,
    "Newton's third law of motion: Whenever one object is exerting a force on a second object, the "
    "second object is simultaneously exerting an equal and opposite force on the first object.",
)
EVIDENCE = {
    "E1": NCERT_LAW,
    "E2": NASA_INERTIA,
    "E3": ISRO_CE20,
    "E4": NCERT_EQUATION,
    "E5": NCERT_LAW_IN_WORDS,
}

LEARN_OK = (
    "Passengers lean forward because of inertia [E1].\n\n"
    "1. Newton's first law states that a moving body keeps moving unless a force acts [E1].\n"
    "2. The brakes stop the bus, not the passenger's upper body.\n\n"
    "**Check:** What stops the passenger in the end?"
)
RESEARCH_OK = (
    "### Answer\nAccording to NASA, aerospace vehicles show inertia too [E2].\n"
    "### What you learned in your textbook\n"
    "Newton's first law states that motion continues unless a force acts [E1].\n"
    "### Inference\nThis suggests the same law applies to a bus and a spacecraft.\n"
    "### Open question\nHow would a loose object move in a braking car? Watch a toy car on a tray."
)


def _cites(*ids: str) -> list[ResolvedCitation]:
    return [resolve(i, EVIDENCE[i], "") for i in ids]


def _check(mode: str, answer: str, cited: tuple[str, ...], connection: str | None = None, **kw: Any):
    return check_grounding(
        mode=mode, answer=answer, connection=connection, citations=_cites(*cited), evidence=EVIDENCE, **kw
    )


def test_a_precise_learn_answer_raises_no_warning() -> None:
    assert _check("learn", LEARN_OK, ("E1",)) == []


def test_a_precise_research_answer_raises_no_warning() -> None:
    assert _check("research", RESEARCH_OK, ("E1", "E2")) == []


def test_the_law_cited_only_to_nasa_is_flagged() -> None:
    # The live bus answer: Newton's first law cited to NASA although NCERT evidence was present.
    answer = "Newton's first law states that an object in motion stays in motion [E2].\n\n**Check:** Why?"
    w = _check("learn", answer, ("E2",))
    assert "primary_source_not_cited" in w and "law_cited_to_supplementary_only" in w


def test_numbers_need_a_citation_but_steps_and_latex_do_not() -> None:
    answer = (
        "1. The bus slows from 20 m/s to 0 in 4 s.\n2. Here $v = u + at$ applies [E4].\n\n**Check:** Why?"
    )
    assert _check("learn", answer, ("E4",)) == ["uncited_number"]
    cited = "1. The bus slows from 20 m/s to 0 in 4 s [E4].\n2. $F = ma$ [E4].\n\n**Check:** Why?"
    assert _check("learn", cited, ("E4",)) == []


def test_formula_cited_to_a_law_stated_only_in_words_is_flagged() -> None:
    # Live 2026-12-09: "what is the formula for Newton's third law" got this sentence, citing
    # NCERT's At a Glance, which states the law only in words.
    answer = (
        r"Newton's third law describes equal and opposite forces [E5], so it is written as "
        r"$F_{A \text{ on } B} = -F_{B \text{ on } A}$, where $F$ is force in newtons ($\text{N}$)."
    )
    assert _check("learn", answer, ("E5",)) == ["formula_not_in_cited_evidence"]
    # The shape the prompt now asks for: the law in words, cited, and no formula claimed.
    honest = (
        "Newton's third law says the two forces are equal and opposite [E5]. "
        "The textbook states this law in words and gives no formula."
    )
    assert _check("learn", honest, ("E5",)) == []
    # Live 2026-12-09 after the prompt change: the symbolic form is added in its own sentence,
    # labelled as not from the textbook, so it is not a misattribution.
    labelled = (
        honest
        + r" In symbols, it is often written as $F_{A \to B} = -F_{B \to A}$,"
        + " which is not given in the textbook."
    )
    assert _check("learn", labelled, ("E5",)) == []
    # A summary that states a law in words ("proportional to") does not support a formula.
    words = _chunk(
        6, 0.7, "The acceleration is proportional to the net force and inversely proportional to mass."
    )
    unsupported = r"So $F = ma$ [E9]."
    w = check_grounding(
        mode="learn",
        answer=unsupported,
        connection=None,
        citations=[resolve("E9", words, "")],
        evidence={"E9": words},
    )
    assert w == ["formula_not_in_cited_evidence"]


def test_a_formula_in_the_cited_passage_and_a_computed_value_are_not_flagged() -> None:
    assert _check("learn", "From $F = ma$, force grows with acceleration [E4].", ("E4",)) == []
    value = r"The car's acceleration is $a = 2\,\text{m/s}^2$ [E1]."
    assert "formula_not_in_cited_evidence" not in _check("learn", value, ("E1",))


def test_named_examples_must_appear_in_the_evidence() -> None:
    answer = "ISRO's CE20 engine works in vacuum [E3]; so does LVM3 [E3].\n\n**Check:** Why?"
    assert _check("learn", answer, ("E1", "E3")) == ["named_example_not_in_evidence: LVM3"]


def test_connection_must_cite_evidence_and_hold_no_question() -> None:
    w = _check("learn", LEARN_OK, ("E1",), connection="The laws matter in everyday life. Can you name one?")
    assert w == ["connection_uncited", "mode_shape: question_in_connection"]
    assert _check("learn", LEARN_OK, ("E1", "E2"), connection="NASA vehicles show inertia [E2].") == []
    # An everyday application (seat belts) rests on the NCERT law it applies.
    seat_belt = "A seat belt supplies the force that stops your body, which tends to keep moving [E1]."
    assert _check("learn", LEARN_OK, ("E1",), connection=seat_belt) == []
    assert _check("learn", LEARN_OK, ("E1",), connection="Seat belts use it [E7].") == ["connection_uncited"]


@pytest.mark.parametrize(
    ("mode", "answer", "kw", "expected"),
    [
        ("learn", "Inertia [E1].", {}, []),  # a short answer is the Learn shape (no check line needed)
        ("learn", "Inertia [E1]. " + "word " * 140, {}, ["mode_shape: too_long (142 words > 130)"]),
        (
            "research",
            "### What you learned in your textbook\nInertia [E1].",
            {},
            [
                "mode_shape: research_section_missing (answer)",
                "mode_shape: research_section_missing (inference)",
                "mode_shape: research_section_missing (open question)",
            ],
        ),
        (
            "challenge",
            "word " * 175 + "[E1]?",
            {"awaiting_student_attempt": True},
            ["mode_shape: too_long (176 words > 170)"],
        ),
        ("challenge", "A runner covers 20 m in 2 s. Share it. [E1]", {"awaiting_student_attempt": True}, []),
        ("challenge", "word " * 175 + "[E1].", {}, []),  # an evaluated attempt may be longer
    ],
)
def test_mode_shapes(mode: str, answer: str, kw: dict[str, Any], expected: list[str]) -> None:
    assert _check(mode, answer, ("E1",), **kw) == expected


def test_a_guiding_challenge_question_may_rest_on_supplementary_evidence() -> None:
    q = "Which property makes your body keep moving [E2]? Think about the first law."
    assert _check("challenge", q, ("E2",), awaiting_student_attempt=True) == []


def test_no_primary_warning_when_no_ncert_evidence_was_given() -> None:
    evidence: dict[str, RetrievedChunk] = {"E2": NASA_INERTIA}
    w = check_grounding(
        mode="learn",
        answer="Newton's first law states it [E2].\n\n**Check:** Why?",
        connection=None,
        citations=[resolve("E2", NASA_INERTIA, "")],
        evidence=evidence,
    )
    assert w == []


def test_tutor_reports_grounding_warnings_on_answered_replies_only(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_retrieval(monkeypatch, [_chunk(1, 0.80), _chunk(2, 0.72)])
    service, _ = _service(GenResponse(_llm_json(answer_markdown="F = ma [E1]. " + "word " * 140)))
    assert any(w.startswith("mode_shape: too_long") for w in _ask(service).diagnostics.warnings)
    service, _ = _service(GenResponse(_llm_json(status="clarification_needed", answer_markdown="Which?")))
    assert not any(w.startswith("mode_shape") for w in _ask(service).diagnostics.warnings)


# --------------------------------------------------------------------------- NCERT-aware concept query

EXPANSION = SETTINGS.model_copy(
    update={
        "retrieval_expansion": True,
        "retrieval_expansion_below": 0.5,  # the score trigger stays out of the way
        "retrieval_expansion_min_kept": 0,
        "retrieval_expansion_primary_below": 0.68,
    }
)
CONCEPT = GenResponse('{"in_scope": true, "query": "inertia Newton first law"}')


def test_should_expand_when_no_strong_textbook_match() -> None:
    service, _ = _service(settings=EXPANSION)
    assert service._should_expand(None, 0.69, 5, own_primary_best=0.664)  # the live bus case
    assert not service._should_expand(None, 0.69, 5, own_primary_best=0.78)
    assert service._should_expand(None, 0.69, 5, own_primary_best=-1.0)  # no NCERT candidate at all
    off = EXPANSION.model_copy(update={"retrieval_expansion_primary_below": -1.0})
    service_off, _ = _service(settings=off)
    assert not service_off._should_expand(None, 0.69, 5, own_primary_best=-1.0)


def test_weak_textbook_match_sends_one_concept_query(monkeypatch: pytest.MonkeyPatch) -> None:
    nasa = _chunk(9, 0.80, "Inertia in aerospace.", category="supplementary_nasa")
    fake_retrieval(monkeypatch, [nasa, _chunk(1, 0.675)])
    service, api = _service(CONCEPT, GenResponse(_llm_json()), settings=EXPANSION)
    a = _ask(service)
    assert a.diagnostics.retrieval.expansion is not None
    assert a.diagnostics.retrieval.expansion.method == "expanded" and len(api.requests) == 2


def test_strong_textbook_match_sends_no_concept_query(monkeypatch: pytest.MonkeyPatch) -> None:
    nasa = _chunk(9, 0.80, "Inertia in aerospace.", category="supplementary_nasa")
    fake_retrieval(monkeypatch, [nasa, _chunk(1, 0.75)])
    service, api = _service(GenResponse(_llm_json()), settings=EXPANSION)
    a = _ask(service)
    assert a.diagnostics.retrieval.expansion is None and len(api.requests) == 1


def test_concept_query_may_run_after_a_failed_rewrite_but_not_after_a_rewrite() -> None:
    from app.schemas.tutor import RewriteDiagnostics

    service, _ = _service(settings=EXPANSION)
    fallback = RewriteDiagnostics(method="fallback", original="q", query="prev q", fallback_reason="timeout")
    rewritten = RewriteDiagnostics(method="rewritten", original="q", query="q2")
    assert service._should_expand(fallback, 0.69, 5, own_primary_best=0.664)  # live Q2, 2026-12-08
    assert not service._should_expand(rewritten, 0.69, 5, own_primary_best=0.664)


def test_an_attributed_nasa_definition_is_not_flagged() -> None:
    # Live Research answer (answer_quality_20261208T155056Z): attributed as the prompt asks.
    answer = RESEARCH_OK.replace(
        "According to NASA, aerospace vehicles show inertia too [E2].",
        "According to NASA, an object's tendency to resist changes in motion is called inertia [E2].",
    )
    assert _check("research", answer, ("E1", "E2")) == []
    unattributed = "This tendency is called inertia [E2].\n\n**Check:** Why?"
    assert _check("learn", unattributed, ("E1", "E2")) == ["law_cited_to_supplementary_only"]
