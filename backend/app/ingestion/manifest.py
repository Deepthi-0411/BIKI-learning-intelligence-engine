"""Typed access to ``sources_manifest.yaml``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from app.models.knowledge import SOURCE_CATEGORIES

MANIFEST_PATH = Path(__file__).with_name("sources_manifest.yaml")
DateBasis = Literal["stated_on_page", "page_metadata", "imprint_page", "not_stated"]
_DATE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")


class SourceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(pattern=r"^[A-Z0-9][A-Z0-9-]{2,63}$")
    title: str
    publisher: str
    edition: str | None = None
    publication_date: str | None = None
    modified_date: str | None = None
    date_basis: DateBasis
    chapter: str | None = None
    url: HttpUrl
    format: Literal["pdf", "html"]
    category: str
    curriculum_topic: str
    curriculum_connection: str | None = None
    book_pages: str | None = None
    license_note: str

    @field_validator("category")
    @classmethod
    def _known_category(cls, v: str) -> str:
        if v not in SOURCE_CATEGORIES:
            raise ValueError(f"unknown category {v!r}; allowed: {SOURCE_CATEGORIES}")
        return v

    @field_validator("publication_date", "modified_date")
    @classmethod
    def _iso_partial_date(cls, v: str | None) -> str | None:
        if v is not None and not _DATE.match(v):
            raise ValueError("use YYYY, YYYY-MM or YYYY-MM-DD")
        return v

    @property
    def is_supplementary(self) -> bool:
        return self.category.startswith("supplementary_")

    @property
    def raw_filename(self) -> str:
        return f"{self.source_id}.{self.format}"


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    sources: list[SourceSpec]

    @field_validator("sources")
    @classmethod
    def _unique_ids(cls, v: list[SourceSpec]) -> list[SourceSpec]:
        ids = [s.source_id for s in v]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate source_id: {dupes}")
        return v

    def get(self, source_id: str) -> SourceSpec:
        for s in self.sources:
            if s.source_id == source_id:
                return s
        raise KeyError(source_id)


def load_manifest(path: Path = MANIFEST_PATH) -> Manifest:
    return Manifest.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
