"""Provider-neutral generation result types and the structured-output schema helper."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from app.services.provider_http import Attempt


@dataclass
class Usage:
    """Token counts as reported by the API. ``None`` when the response omits a value."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    thoughts_tokens: int | None = None  # thinking tokens, when the API reports them

    def add(self, other: Usage) -> Usage:
        def plus(a: int | None, b: int | None) -> int | None:
            return None if a is None and b is None else (a or 0) + (b or 0)

        return Usage(
            plus(self.input_tokens, other.input_tokens),
            plus(self.output_tokens, other.output_tokens),
            plus(self.thoughts_tokens, other.thoughts_tokens),
        )


@dataclass
class GenerationResult:
    text: str
    model_requested: str  # the model this call was sent to
    model_used: str  # the model version the response reports
    model_version: str | None
    response_id: str | None
    finish_reason: str | None
    usage: Usage
    latency_ms: float
    attempts: list[Attempt]
    request_id: str | None = None
    provider: str = "gemini"
    provider_fallback_reason: str | None = None

    @property
    def retries(self) -> int:
        return max(0, len(self.attempts) - 1)

    @property
    def http_status(self) -> int | None:
        return self.attempts[-1].status if self.attempts else None

    @property
    def server_timing(self) -> str | None:
        return next((a.server_timing for a in reversed(self.attempts) if a.server_timing), None)


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``schema`` with ``additionalProperties: false`` on every object.

    Every property must also be ``required`` (the output contract uses plain required fields; an
    empty string means "none"), so a missing field is a schema violation, not a silent default.
    """
    out = copy.deepcopy(schema)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
                props = node.get("properties", {})
                missing = set(props) - set(node.get("required", []))
                if missing:
                    raise ValueError(f"strict structured output needs every property required: {missing}")
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(out)
    return out
