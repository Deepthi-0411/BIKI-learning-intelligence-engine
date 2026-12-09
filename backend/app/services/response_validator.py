"""Parse the model's JSON text into ``TutorLLMOutput``. No repair here; see TutorService."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pydantic import ValidationError

from app.schemas.tutor import LLM_OUTPUT_JSON_SCHEMA, TutorLLMOutput

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)
# A LaTeX command written with ONE backslash inside a JSON string ("\text{m/s}", "\frac", "\beta",
# "\rho") is read by json.loads as a control character (\t tab, \f form feed, \b backspace, \r)
# followed by the rest of the word, so "m/s" reached the student as "<TAB>ext{m/s}". An unescaped
# backslash, then t/b/f/r, then another letter is never a sensible JSON escape here, so its backslash
# is doubled before parsing. "\n" + letter is usually a real newline before a word, so only known
# commands are repaired for n.
_LATEX_ESCAPE = re.compile(
    r"(?<!\\)((?:\\\\)*)\\(?=[tbfr][a-zA-Z]|n(?:eq|abla|u|ewline|ot|leq|geq)(?![a-zA-Z]))"
)
_REQUIRED_FIELDS = frozenset(LLM_OUTPUT_JSON_SCHEMA["required"])


@dataclass(frozen=True)
class ParseResult:
    output: TutorLLMOutput | None
    error: str | None


def repair_latex_escapes(text: str) -> str:
    """Double the backslash of LaTeX commands that JSON would turn into control characters."""
    return _LATEX_ESCAPE.sub(lambda m: m.group(1) + "\\\\", text)


def parse_output(text: str) -> ParseResult:
    match = _FENCE.match(text)
    if match:  # JSON mode should not add fences, but a fenced object is still the same object
        text = match.group(1)
    text = repair_latex_escapes(text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return ParseResult(None, f"not valid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}")
    if not isinstance(data, dict):
        return ParseResult(None, f"expected a JSON object, got {type(data).__name__}")
    try:
        output = TutorLLMOutput.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'root'}: {e['msg']}" for e in exc.errors()[:8]
        )
        return ParseResult(None, f"schema mismatch: {problems}")
    missing = sorted(_REQUIRED_FIELDS - data.keys())
    if missing:
        return ParseResult(None, f"missing required fields: {', '.join(missing)}")
    return ParseResult(output, None)
