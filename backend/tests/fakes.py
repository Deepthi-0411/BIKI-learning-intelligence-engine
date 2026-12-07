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
