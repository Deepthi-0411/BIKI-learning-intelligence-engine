"""Challenge mode hints: a configurable limit and an honest count (no fixed cap of 3)."""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.schemas.tutor import TutorLLMOutput
from app.services.prompt_builder import Turn, build_prompt, prompt_version
from app.services.tutor_service import closed_without_correct_attempt, honest_hint_level


def _out(hint_level: int, awaiting: bool = True) -> TutorLLMOutput:
    return TutorLLMOutput(
        status="answered", answer_markdown="x", hint_level=hint_level, awaiting_student_attempt=awaiting
    )


def _tutor(hint_level: int, awaiting: bool = True, mode: str = "challenge") -> Turn:
    return Turn(role="tutor", text="q?", mode=mode, hint_level=hint_level, awaiting_student_attempt=awaiting)


def test_count_rises_by_at_most_one_per_turn() -> None:
    warnings: list[str] = []
    # The live bug: the second attempt was reported as 3 hints after 1.
    assert honest_hint_level("challenge", _out(3), [_tutor(1)], 5, warnings) == 2
    assert warnings == ["hint_level_adjusted: 3 -> 2"]


def test_new_question_starts_from_zero() -> None:
    warnings: list[str] = []
    assert honest_hint_level("challenge", _out(2), [], 5, warnings) == 1
    finished = [_tutor(4, awaiting=False)]  # the previous question is closed
    assert honest_hint_level("challenge", _out(1), finished, 5, []) == 1
    learn_before = [_tutor(0, awaiting=False, mode="learn")]
    assert honest_hint_level("challenge", _out(0), learn_before, 5, []) == 0


def test_count_can_pass_three_and_stops_at_the_limit() -> None:
    assert honest_hint_level("challenge", _out(4), [_tutor(3)], 5, []) == 4
    assert honest_hint_level("challenge", _out(6), [_tutor(5)], 5, []) == 5
    assert honest_hint_level("challenge", _out(7), [_tutor(6)], 7, []) == 7


def test_honest_count_is_kept_and_other_modes_are_zero() -> None:
    warnings: list[str] = []
    assert honest_hint_level("challenge", _out(2), [_tutor(1)], 5, warnings) == 2 and warnings == []
    assert honest_hint_level("learn", _out(2), [], 5, []) == 0
    assert honest_hint_level("challenge", None, [_tutor(1)], 5, []) == 0


def test_model_output_accepts_more_than_three_hints() -> None:
    assert _out(7).hint_level == 7
    with pytest.raises(ValueError):
        _out(11)


def test_challenge_prompt_states_the_configured_limit_and_no_fixed_three() -> None:
    system = build_prompt("challenge", "q", [], max_hints=6).system_instruction
    assert "`hint_level` has reached 6" in system and "{max_hints}" not in system
    assert "at most 3" not in system and "reached 3" not in system
    assert "answer it directly" in system  # after a finished question (M8 MT3 t4)
    assert "{max_hints}" not in build_prompt("learn", "q", []).system_instruction
    assert prompt_version().startswith("sha256:")


def test_challenge_never_gives_the_answer_away() -> None:
    # Owner, 2026-12-09: "answer dumping should not be done so remove show answer completely".
    system = build_prompt("challenge", "q", [], max_hints=5).system_instruction
    assert "Never give the answer away" in system
    assert "as soon as the student asks for the answer" not in system
    assert "Reveal" not in system


def test_challenge_teaches_after_a_wrong_answer() -> None:
    # Owner, 2026-12-10: say it is not quite right, what was misunderstood, and teach another way.
    system = build_prompt("challenge", "q", [], max_hints=5).system_instruction
    for label in ("**Not quite right.**", "**What you misunderstood:**", "**Think of it this way:**"):
        assert label in system
    assert "never `out_of_scope`" in system


def test_closing_an_open_question_without_a_correct_attempt_is_flagged() -> None:
    open_q = [_tutor(2)]
    assert closed_without_correct_attempt(
        "challenge", _out(2, awaiting=False), open_q, "The answer is 4 m/s²."
    )
    assert not closed_without_correct_attempt(
        "challenge", _out(2, awaiting=False), open_q, "**Correct.** Yes."
    )
    assert not closed_without_correct_attempt("challenge", _out(3), open_q, "Here is a smaller step...")
    assert not closed_without_correct_attempt("challenge", _out(0, awaiting=False), [], "Answer.")
    assert not closed_without_correct_attempt("learn", _out(0, awaiting=False), open_q, "Answer.")


def test_setting_default_and_bounds() -> None:
    assert Settings.model_fields["challenge_max_hints"].default == 5
    with pytest.raises(ValueError):
        Settings(challenge_max_hints=0)
