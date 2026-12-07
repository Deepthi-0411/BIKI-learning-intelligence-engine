"""Test doubles for the Gemini embedding client. Deterministic, offline, no API key needed."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

DIM = 768


def bag_of_words_vector(text: str, dim: int = DIM) -> list[float]:
    """Hash each word into a bucket: texts sharing words get a high cosine similarity."""
    v = [0.0] * dim
    for word in re.findall(r"[a-z]+", text.lower()):
        v[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim] += 1.0
    if not any(v):
        v[0] = 1.0
    return v


@dataclass
class _Embedding:
    values: list[float]


@dataclass
class _Usage:
    prompt_token_count: int


@dataclass
class _Response:
    embeddings: list[_Embedding]
    usage_metadata: _Usage


class ApiError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"status {code}")
        self.code = code


@dataclass
class FakeModels:
    dim: int = DIM
    fail_with: list[int] = field(default_factory=list)  # status codes raised by the next calls
    drop_one: bool = False  # return one embedding fewer than asked for
    calls: list[list[str]] = field(default_factory=list)

    def embed_content(self, *, model: str, contents: list[Any], config: Any) -> _Response:
        if self.fail_with:
            raise ApiError(self.fail_with.pop(0))
        texts = [c.parts[0].text for c in contents]
        self.calls.append(texts)
        vectors = [bag_of_words_vector(t, self.dim) for t in texts]
        if self.drop_one:
            vectors = vectors[:-1]
        return _Response([_Embedding(v) for v in vectors], _Usage(sum(len(t) // 4 for t in texts)))


@dataclass
class FakeGenaiClient:
    models: FakeModels = field(default_factory=FakeModels)


# --------------------------------------------------------------------------- generation


@dataclass
class _FinishReason:
    name: str


@dataclass
class _Candidate:
    finish_reason: _FinishReason


@dataclass
class _GenUsage:
    prompt_token_count: int | None
    candidates_token_count: int | None
    thoughts_token_count: int | None


@dataclass
class GenResponse:
    text: str
    model_version: str | None = "fake-model-001"
    finish_reason: str = "STOP"
    usage: tuple[int | None, int | None, int | None] = (100, 50, 20)

    @property
    def candidates(self) -> list[_Candidate]:
        return [_Candidate(_FinishReason(self.finish_reason))]

    @property
    def usage_metadata(self) -> _GenUsage:
        return _GenUsage(*self.usage)


@dataclass
class FakeGenModels:
    """Plays back scripted results in order: a GenResponse, or an exception to raise."""

    script: list[Any] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    model_names: dict[str, list[str]] = field(default_factory=dict)  # for models.get

    def generate_content(self, *, model: str, contents: str, config: Any) -> GenResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def get(self, *, model: str) -> Any:
        if model not in self.model_names:
            raise ApiError(404)

        @dataclass
        class _Model:
            name: str
            supported_actions: list[str]

        return _Model(f"models/{model}", self.model_names[model])


@dataclass
class FakeGenClient:
    models: FakeGenModels = field(default_factory=FakeGenModels)
