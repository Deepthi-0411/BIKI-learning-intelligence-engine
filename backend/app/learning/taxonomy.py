"""The Level 2 concept taxonomy (``concepts.yaml``): loading, validation and the numeric check.

The taxonomy is curriculum structure written by the candidate: concepts with their NCERT sections
and key ideas, misconception codes, and the ten dataset prompts mapped to a concept. It holds no
student labels. ``numeric_check`` compares the numbers in a student's answer with the physically
correct values of a known numeric question, which is how a calculation slip is told apart from a
wrong method without asking the model.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

TAXONOMY_PATH = Path(__file__).with_name("concepts.yaml")


class Concept(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z_]+\.[a-z_]+$")
    topic: str
    name: str
    ncert_sections: tuple[str, ...]
    key_ideas: tuple[str, ...] = Field(min_length=1)


class Misconception(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(pattern=r"^MC_[A-Z_]+$")
    description: str
    concepts: tuple[str, ...] = Field(min_length=1)


class ExpectedNumber(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    value: float
    unit: str


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str
    concept: str
    expected_numbers: tuple[ExpectedNumber, ...] = ()


class Taxonomy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int
    concepts: tuple[Concept, ...]
    misconceptions: tuple[Misconception, ...]
    items: tuple[Item, ...]

    @model_validator(mode="after")
    def _references_exist(self) -> Taxonomy:
        ids = [c.id for c in self.concepts]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate concept id")
        codes = [m.code for m in self.misconceptions]
        if len(set(codes)) != len(codes):
            raise ValueError("duplicate misconception code")
        for m in self.misconceptions:
            unknown = set(m.concepts) - set(ids)
            if unknown:
                raise ValueError(f"{m.code} names unknown concepts {sorted(unknown)}")
        for item in self.items:
            if item.concept not in ids:
                raise ValueError(f"item maps to unknown concept {item.concept!r}")
        return self

    # ------------------------------------------------------------------ lookups
    def concept(self, concept_id: str) -> Concept:
        for c in self.concepts:
            if c.id == concept_id:
                return c
        raise KeyError(concept_id)

    def misconception(self, code: str) -> Misconception:
        for m in self.misconceptions:
            if m.code == code:
                return m
        raise KeyError(code)

    @property
    def concept_ids(self) -> list[str]:
        return [c.id for c in self.concepts]

    @property
    def codes(self) -> list[str]:
        return [m.code for m in self.misconceptions]

    def topics(self) -> list[str]:
        return list(dict.fromkeys(c.topic for c in self.concepts))

    def concepts_for_topic(self, topic: str) -> list[Concept]:
        return [c for c in self.concepts if c.topic == topic]

    def codes_for_concept(self, concept_id: str) -> list[str]:
        return [m.code for m in self.misconceptions if concept_id in m.concepts]

    def item_for(self, question: str) -> Item | None:
        key = normalise(question)
        return next((i for i in self.items if normalise(i.question) == key), None)


@lru_cache(maxsize=1)
def load_taxonomy(path: Path = TAXONOMY_PATH) -> Taxonomy:
    return Taxonomy.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


_FOLD = str.maketrans(
    {
        "\u2212": "-",  # minus sign
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00d7": " ",  # multiplication sign (2 times 5 written with it)
    }
)


def normalise(text: str) -> str:
    """Case, width, dash and whitespace folding used for question matching and quote checks."""
    text = unicodedata.normalize("NFKC", text).translate(_FOLD)
    return re.sub(r"\s+", " ", text).strip().lower()


# ---------------------------------------------------------------------------- numeric check

NumericOutcome = Literal["match", "mismatch", "no_number", "not_applicable"]
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?")
_WORD_NUMBERS = {"zero": 0.0, "no": None}  # "zero displacement"; "no" is never a number


class NumericCheck(BaseModel):
    """Result of comparing the answer's numbers with the item's expected values."""

    outcome: NumericOutcome
    expected: list[ExpectedNumber] = Field(default_factory=list)
    found: list[float] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)  # labels of expected values not found


def numbers_in(answer: str) -> list[float]:
    text = normalise(answer)
    # "(10 - 2)/4 = 2" style working: every number counts; the check asks whether the expected
    # values appear, so intermediate numbers do not cause a mismatch on their own.
    found = [float(m.group()) for m in _NUMBER.finditer(text)]
    for word, value in _WORD_NUMBERS.items():
        if value is not None and re.search(rf"\b{word}\b", text):
            found.append(value)
    return found


def numeric_check(item: Item | None, answer: str) -> NumericCheck:
    """``match`` when every expected value appears in the answer (within 1 %), ``mismatch`` when the
    answer states numbers but some expected value is absent, ``no_number`` when it states none.

    Deliberately simple: it does not parse units or which number is the "final" one. A
    ``mismatch`` is evidence for the evaluator and the rules, never a verdict by itself (the
    student may have written the right number in words, or a correct intermediate step).
    """
    if item is None or not item.expected_numbers:
        return NumericCheck(outcome="not_applicable")
    found = numbers_in(answer)
    expected = list(item.expected_numbers)
    if not found:
        return NumericCheck(outcome="no_number", expected=expected, missing=[e.label for e in expected])

    def present(value: float) -> bool:
        return any(abs(f - value) <= max(1e-9, abs(value) * 0.01) for f in found)

    missing = [e.label for e in expected if not present(e.value)]
    return NumericCheck(
        outcome="mismatch" if missing else "match", expected=expected, found=found, missing=missing
    )
