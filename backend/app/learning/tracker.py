"""Misconception status, concept learning state and the next-activity recommendation.

All three are deterministic rules over a student's stored evaluations, replayed in the order the
student answered (``occurred_at``). No model call and no numeric score: each output names the rule
that produced it and the evaluations it rests on, so every change can be explained.

``replay`` is pure. The service persists its output with insert-if-absent keyed on the triggering
evaluation, so replaying the same evaluations twice adds nothing, and a new evaluation adds only
the rows it triggers. Earlier rows are never edited: a revised diagnosis is a new row that names
the previous status.

Misconception status (per student and code)
    suspected            one answer shows the idea (a quoted error of type "misconception")
    confirmed            two or more separate answers show it (across turns or sessions)
    needs_more_evidence  a confirmed idea met one explained correct answer on a linked concept, or a
                         suspected idea met an answer that cannot settle it (unexplained or unclear)
    resolved             later explained correct answers on a linked concept contradict it: one for
                         a suspected idea, two for a confirmed one
    A resolved idea that shows up again becomes suspected again (the history keeps both).
    Careless wording, numerical slips, incomplete answers and missing evidence never count.

Concept learning state (per student and concept)
    emerging    the latest answer on the concept is incorrect, or a confirmed misconception linked
                to it is open
    secure      the latest answer is correct and explained, at least two answers on the concept are
                correct and explained, and no linked misconception is open
    developing  anything in between (one explained correct answer, correct but unexplained,
                partially correct, correct with flawed reasoning, an open suspected misconception)
    no_evidence nothing judgeable yet (an unclear answer keeps the previous state)

Self-reported confidence is never evidence of correctness. It only changes the wording and
priority note of a recommendation ("stated with high confidence").
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.learning.taxonomy import Taxonomy

OPEN_STATUSES = frozenset({"suspected", "confirmed", "needs_more_evidence"})


@dataclass(frozen=True)
class Fact:
    """One stored evaluation, reduced to what the rules read."""

    evaluation_id: str
    occurred_at: datetime
    turn_label: str  # "S01 t3" for imported turns, "live 14:02" for live answers
    concept_id: str
    verdict: str
    reasoning: str
    error_type: str
    misconception_code: str | None
    confidence: str | None = None

    @property
    def explained_correct(self) -> bool:
        return self.verdict == "correct" and self.reasoning == "sound"


@dataclass
class MisconceptionChange:
    evaluation_id: str
    occurred_at: datetime
    code: str
    status: str
    previous_status: str | None
    rule: str
    supporting: list[str]
    counter: list[str]


@dataclass
class StateChange:
    evaluation_id: str
    occurred_at: datetime
    concept_id: str
    state: str
    previous_state: str | None
    rule: str
    evidence: list[str]
    counts: dict[str, int]


@dataclass
class RecommendationOut:
    evaluation_id: str
    occurred_at: datetime
    topic: str
    concept_id: str
    activity: str
    rule: str
    rationale: str
    task_prompt: str
    evidence: list[str]


@dataclass
class _Code:
    status: str | None = None
    supporting: list[Fact] = field(default_factory=list)  # since it last opened
    counter: list[Fact] = field(default_factory=list)  # explained correct answers since the last sighting
    was_confirmed: bool = False


@dataclass
class Replay:
    misconceptions: list[MisconceptionChange]
    states: list[StateChange]
    recommendations: list[RecommendationOut]
    code_status: dict[str, _Code]
    concept_state: dict[str, StateChange]


def _lower_first(text: str) -> str:
    """Lower-case only the first letter, so symbols such as "F = ma" keep their case."""
    return text[:1].lower() + text[1:]


def _labels(facts: list[Fact]) -> str:
    return ", ".join(f.turn_label for f in facts)


# ---------------------------------------------------------------------------- misconceptions


def _update_codes(fact: Fact, codes: dict[str, _Code], taxonomy: Taxonomy) -> list[MisconceptionChange]:
    changes: list[MisconceptionChange] = []

    def emit(code: str, c: _Code, previous: str | None, rule: str) -> None:
        changes.append(
            MisconceptionChange(
                evaluation_id=fact.evaluation_id,
                occurred_at=fact.occurred_at,
                code=code,
                status=c.status or "suspected",
                previous_status=previous,
                rule=rule,
                supporting=[f.evaluation_id for f in c.supporting],
                counter=[f.evaluation_id for f in c.counter],
            )
        )

    # 1. The answer shows a known misconception.
    if fact.misconception_code is not None and fact.error_type == "misconception":
        code = fact.misconception_code
        c = codes.setdefault(code, _Code())
        previous = c.status
        if previous in (None, "resolved"):
            c.supporting, c.counter, c.was_confirmed = [fact], [], False
            c.status = "suspected"
            rule = (
                f"Seen again in {fact.turn_label} after it had been resolved"
                if previous == "resolved"
                else f"First answer showing this idea ({fact.turn_label}); one answer cannot confirm it"
            )
        else:
            c.supporting.append(fact)
            c.counter = []
            if len({f.turn_label for f in c.supporting}) >= 2:
                c.status, c.was_confirmed = "confirmed", True
                rule = f"Shown in {len(c.supporting)} separate answers ({_labels(c.supporting)})"
            else:
                rule = f"Shown again in {fact.turn_label}"
        emit(code, c, previous, rule)

    # 2. The answer is about a concept linked to an open misconception (and does not show it).
    for code, c in codes.items():
        if c.status not in OPEN_STATUSES or code == fact.misconception_code:
            continue
        if fact.concept_id not in taxonomy.misconception(code).concepts:
            continue
        previous = c.status
        if fact.explained_correct:
            c.counter.append(fact)
            needed = 2 if c.was_confirmed else 1
            if len(c.counter) >= needed:
                c.status = "resolved"
                rule = f"Contradicted by explained correct answers ({_labels(c.counter)})"
            else:
                c.status = "needs_more_evidence"
                rule = (
                    f"One explained correct answer since ({fact.turn_label}); "
                    "a confirmed idea needs two to count as resolved"
                )
        elif previous == "suspected" and (
            fact.verdict == "insufficient_evidence"
            or (fact.verdict == "correct" and fact.reasoning == "absent")
        ):
            c.status = "needs_more_evidence"
            rule = f"{fact.turn_label} neither shows nor contradicts it (answer unexplained or unclear)"
        else:
            continue
        if c.status != previous:
            emit(code, c, previous, rule)
    return changes


# ---------------------------------------------------------------------------- learning state


def _counts(facts: list[Fact]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for f in facts:
        out[f.verdict] += 1
        if f.explained_correct:
            out["explained_correct"] += 1
        if f.reasoning == "absent":
            out["reasoning_absent"] += 1
        if f.error_type in ("numerical_error", "careless_wording", "misconception"):
            out[f.error_type] += 1
    return dict(out)


def _concept_state(
    concept_id: str,
    facts: list[Fact],
    codes: dict[str, _Code],
    taxonomy: Taxonomy,
    previous: StateChange | None,
) -> tuple[str, str]:
    latest = facts[-1]
    linked = taxonomy.codes_for_concept(concept_id)
    open_codes = {k: codes[k].status for k in linked if k in codes and codes[k].status in OPEN_STATUSES}
    explained = [f for f in facts if f.explained_correct]

    if latest.verdict == "insufficient_evidence":
        state = previous.state if previous else "no_evidence"
        return state, f"{latest.turn_label} could not be judged; state unchanged until clearer evidence"
    if latest.verdict == "incorrect":
        code = latest.misconception_code
        if code is not None and code in codes and codes[code].status == "resolved":
            later = _labels(codes[code].counter)
            return "developing", f"{latest.turn_label} showed {code}, since contradicted by {later}"
        return "emerging", f"Latest answer on this concept ({latest.turn_label}) is incorrect"
    confirmed = [k for k, s in open_codes.items() if s == "confirmed"]
    if confirmed:
        return "emerging", f"Confirmed misconception open: {', '.join(confirmed)}"
    if latest.explained_correct and len(explained) >= 2 and not open_codes:
        return "secure", f"{len(explained)} correct, explained answers ({_labels(explained)}); none open"
    if latest.explained_correct and not open_codes:
        return (
            "developing",
            f"One correct, explained answer ({latest.turn_label}); one more is needed for secure",
        )
    if open_codes:
        return (
            "developing",
            f"Not secure while {', '.join(open_codes)} is {'/'.join(set(open_codes.values()))}",
        )
    reason = {
        "correct": f"Correct but unexplained ({latest.turn_label})",
        "partially_correct": f"Partially correct ({latest.turn_label})",
        "correct_flawed_reasoning": f"Right result, flawed reasoning ({latest.turn_label})",
    }.get(latest.verdict, f"Mixed evidence ({latest.turn_label})")
    return "developing", reason


# ---------------------------------------------------------------------------- recommendation

TASKS = {
    "revisit_concept": (
        "I want to revisit {name}. Ask me one simple question about the basic idea and guide me with hints."
    ),
    "clarifying_question": "Ask me one question that checks whether I really understand {name}.",
    "simpler_question": "Give me a simpler question about {name}.",
    "conceptual_question": "Ask me a 'why' question about {name} so I can explain the reasoning.",
    "numerical_problem": "Give me a numerical problem on {name} to practise the calculation.",
    "challenge_question": "Give me a harder question about {name}.",
}


def _confidence_note(facts: list[Fact]) -> str:
    high = [f for f in facts if f.confidence == "high"]
    return (
        f" Stated with high confidence in {_labels(high)}, so it is worth addressing first." if high else ""
    )


def _recommend(
    fact: Fact,
    topic: str,
    facts: list[Fact],
    codes: dict[str, _Code],
    states: dict[str, StateChange],
    taxonomy: Taxonomy,
) -> RecommendationOut:
    topic_concepts = [c.id for c in taxonomy.concepts_for_topic(topic)]
    in_topic = [f for f in facts if f.concept_id in topic_concepts]
    by_concept: dict[str, list[Fact]] = defaultdict(list)
    for f in in_topic:
        by_concept[f.concept_id].append(f)

    def out(
        concept_id: str, activity: str, rule: str, rationale: str, evidence: list[Fact]
    ) -> RecommendationOut:
        name = taxonomy.concept(concept_id).name
        return RecommendationOut(
            evaluation_id=fact.evaluation_id,
            occurred_at=fact.occurred_at,
            topic=topic,
            concept_id=concept_id,
            activity=activity,
            rule=rule,
            rationale=rationale,
            task_prompt=TASKS[activity].format(name=_lower_first(name)),
            evidence=[f.evaluation_id for f in evidence],
        )

    def target(code: str) -> str:
        linked = [c for c in taxonomy.misconception(code).concepts if c in topic_concepts]
        seen = [f.concept_id for f in codes[code].supporting if f.concept_id in linked]
        return max(linked, key=lambda c: (seen.count(c), -linked.index(c))) if linked else topic_concepts[0]

    open_in_topic = {
        k: c
        for k, c in codes.items()
        if c.status in OPEN_STATUSES and set(taxonomy.misconception(k).concepts) & set(topic_concepts)
    }
    # R1. A confirmed misconception: go back to the idea and the textbook section.
    confirmed = sorted(
        (k for k, c in open_in_topic.items() if c.status == "confirmed"),
        key=lambda k: -len(open_in_topic[k].supporting),
    )
    if confirmed:
        k = confirmed[0]
        c = open_in_topic[k]
        desc = taxonomy.misconception(k).description.rstrip(".")
        note = _confidence_note(c.supporting)
        rationale = f"Answers {_labels(c.supporting)} show the same idea: {_lower_first(desc)}.{note}"
        return out(target(k), "revisit_concept", "R1_confirmed_misconception", rationale, c.supporting)
    # R2. A suspected (or undecided) misconception: one clarifying question before deciding.
    pending = sorted(open_in_topic, key=lambda k: -open_in_topic[k].supporting[-1].occurred_at.timestamp())
    if pending:
        k = pending[0]
        c = open_in_topic[k]
        desc = taxonomy.misconception(k).description.rstrip(".")
        state = "suspected" if c.status == "suspected" else "not yet settled"
        rationale = (
            f"{_labels(c.supporting)} suggests {_lower_first(desc)} ({state}). One more question "
            f"shows whether it is a stable idea or a one-off.{_confidence_note(c.supporting)}"
        )
        return out(
            target(k),
            "clarifying_question",
            "R2_suspected_misconception",
            rationale,
            c.supporting + c.counter,
        )
    # R3. Numerical slips while the concept itself is handled correctly.
    for concept_id, cf in by_concept.items():
        slips = [f for f in cf if f.error_type == "numerical_error"]
        if slips and not any(f.error_type == "misconception" for f in cf):
            rationale = (
                f"The method is right but the arithmetic slipped in {_labels(slips)}; "
                "a calculation problem practises the steps."
            )
            return out(concept_id, "numerical_problem", "R3_numerical_errors", rationale, slips)
    # R4. The latest answer on a concept is wrong without a recognised misconception.
    for concept_id, cf in by_concept.items():
        if cf[-1].verdict == "incorrect":
            rationale = (
                f"The latest answer on this concept ({cf[-1].turn_label}) is incorrect; start smaller."
            )
            return out(concept_id, "simpler_question", "R4_latest_incorrect", rationale, [cf[-1]])
    # R5. Unclear answers: ask before judging.
    for concept_id, cf in by_concept.items():
        if cf[-1].verdict == "insufficient_evidence":
            rationale = (
                f"{cf[-1].turn_label} was too unclear to judge; a clarifying question gathers the evidence."
            )
            return out(concept_id, "clarifying_question", "R5_insufficient_evidence", rationale, [cf[-1]])
    # R6. Right results without the reason (or with a flawed one): ask "why".
    unexplained = {
        cid: [
            f for f in cf if f.verdict in ("correct", "correct_flawed_reasoning") and f.reasoning != "sound"
        ]
        for cid, cf in by_concept.items()
    }
    unexplained = {
        cid: fs for cid, fs in unexplained.items() if fs and not by_concept[cid][-1].explained_correct
    }
    if unexplained:
        cid = max(unexplained, key=lambda c: len(unexplained[c]))
        fs = unexplained[cid]
        flawed = [f for f in fs if f.verdict == "correct_flawed_reasoning"]
        what = "with a flawed reason" if flawed else "without a reason"
        rationale = (
            f"Right results {what} ({_labels(fs)}); explaining why tests the idea, not the memorised answer."
        )
        return out(cid, "conceptual_question", "R6_reasoning_missing", rationale, fs)
    # R7. Partially correct: a smaller step.
    for concept_id, cf in by_concept.items():
        if cf[-1].verdict == "partially_correct":
            rationale = (
                f"{cf[-1].turn_label} was partially correct; a simpler question isolates the missing part."
            )
            return out(concept_id, "simpler_question", "R7_partially_correct", rationale, [cf[-1]])
    # R8. Everything judged is right and explained: stretch on the least-evidenced concept.
    studied = list(by_concept) or topic_concepts
    cid = min(
        studied, key=lambda c: (states[c].state == "secure" if c in states else False, len(by_concept[c]))
    )
    evidence = by_concept.get(cid, [])
    low = [f for f in evidence if f.confidence == "low"]
    note = (
        f" Confidence was reported as low in {_labels(low)} although the answers were right." if low else ""
    )
    rationale = (
        f"Explained correct answers on this topic ({_labels([f for f in in_topic if f.explained_correct])}); "
        f"a harder question on {_lower_first(taxonomy.concept(cid).name)} adds evidence.{note}"
    )
    return out(cid, "challenge_question", "R8_ready_for_challenge", rationale, evidence)


# ---------------------------------------------------------------------------- replay


def replay(facts: list[Fact], taxonomy: Taxonomy) -> Replay:
    """Apply every rule to one student's evaluations in the order they answered."""
    ordered = sorted(facts, key=lambda f: (f.occurred_at, f.evaluation_id))
    codes: dict[str, _Code] = {}
    states: dict[str, StateChange] = {}
    by_concept: dict[str, list[Fact]] = defaultdict(list)
    seen: list[Fact] = []
    mis_out: list[MisconceptionChange] = []
    state_out: list[StateChange] = []
    rec_out: list[RecommendationOut] = []

    for fact in ordered:
        seen.append(fact)
        by_concept[fact.concept_id].append(fact)
        mis_out.extend(_update_codes(fact, codes, taxonomy))

        # Every concept whose misconceptions changed, plus the answered one, gets a fresh state.
        touched = {fact.concept_id}
        for change in mis_out:
            if change.evaluation_id == fact.evaluation_id:
                touched |= {c for c in taxonomy.misconception(change.code).concepts if by_concept.get(c)}
        for concept_id in sorted(touched):
            previous = states.get(concept_id)
            state, rule = _concept_state(concept_id, by_concept[concept_id], codes, taxonomy, previous)
            change = StateChange(
                evaluation_id=fact.evaluation_id,
                occurred_at=fact.occurred_at,
                concept_id=concept_id,
                state=state,
                previous_state=previous.state if previous else None,
                rule=rule,
                evidence=[f.evaluation_id for f in by_concept[concept_id]],
                counts=_counts(by_concept[concept_id]),
            )
            states[concept_id] = change
            state_out.append(change)

        topic = taxonomy.concept(fact.concept_id).topic
        rec_out.append(_recommend(fact, topic, seen, codes, states, taxonomy))

    return Replay(mis_out, state_out, rec_out, codes, states)


def summary(r: Replay) -> dict[str, Any]:
    """Current status per code and state per concept (for logs and tests)."""
    return {
        "misconceptions": {k: c.status for k, c in r.code_status.items()},
        "concepts": {k: s.state for k, s in r.concept_state.items()},
    }
