"""The model's JSON text → TutorLLMOutput, including LaTeX written with single backslashes."""

from __future__ import annotations

import json

import pytest

from app.services.response_validator import parse_output, repair_latex_escapes


def _raw(answer_json_fragment: str) -> str:
    """A complete output object whose answer_markdown is the given raw JSON string body."""
    return (
        '{"status": "answered", "answer_markdown": "' + answer_json_fragment + '", "citations": [], '
        '"premise_correction": "", "clarification_question": "", "hint_level": 0, '
        '"awaiting_student_attempt": false, "contemporary_connection": ""}'
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"$v$ in $\text{m/s}$", r"$v$ in $\text{m/s}$"),  # was "<TAB>ext{m/s}" (the live bug)
        (r"$a = \frac{v - u}{t}$", r"$a = \frac{v - u}{t}$"),  # \f form feed
        (r"$\beta$ and $\rho$", r"$\beta$ and $\rho$"),  # \b backspace, \r carriage return
        (r"$\theta$, $\tau$, $\times$", r"$\theta$, $\tau$, $\times$"),
        (r"$F \neq 0$ and $\nu$", r"$F \neq 0$ and $\nu$"),
    ],
)
def test_single_backslash_latex_survives_parsing(raw: str, expected: str) -> None:
    out = parse_output(_raw(raw)).output
    assert out is not None and out.answer_markdown == expected
    assert not any(c in out.answer_markdown for c in "\t\f\b\r")


def test_real_json_escapes_are_unchanged() -> None:
    raw = r"Line one.\nNext line starts with a word.\n\n**Check:** Why?\t(tabbed)"
    out = parse_output(_raw(raw)).output
    assert out is not None
    assert out.answer_markdown == "Line one.\nNext line starts with a word.\n\n**Check:** Why?\t(tabbed)"


def test_properly_escaped_latex_is_unchanged() -> None:
    text = json.dumps({"a": r"$\text{m/s}$ and $\frac{1}{2}$"})
    assert repair_latex_escapes(text) == text
    assert json.loads(repair_latex_escapes(text))["a"] == r"$\text{m/s}$ and $\frac{1}{2}$"


def test_invalid_output_is_still_reported() -> None:
    assert parse_output("not json").error is not None
