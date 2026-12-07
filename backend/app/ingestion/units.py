"""The parsers' output: an ordered list of text units, each tagged with its section and page."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

UnitKind = Literal["paragraph", "box", "equation_placeholder"]


@dataclass
class Unit:
    """One block of text in reading order.

    ``section`` is the numbered section (``"6.6"``, ``"4.1.2"``) for NCERT, or a heading slug
    for web pages. ``page`` is the printed book page number (PDF page label), when known.
    ``box_title`` names an NCERT side box ("Note", "Ready to Go Beyond", ...).
    """

    kind: UnitKind
    text: str
    section: str
    section_title: str
    page: int | None = None
    box_title: str | None = None
    flags: list[str] = field(default_factory=list)


@dataclass
class ParsedDocument:
    source_id: str
    units: list[Unit]
    title: str | None = None
    stated_dates: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
