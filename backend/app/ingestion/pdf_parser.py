"""NCERT chapter PDF -> ordered text units with section numbers and printed page numbers.

Layout rules were derived by inspecting the 2026 NCERT Grade 9 Science chapter PDFs
(fonts, sizes and positions of each block):

* Running header (top band) and footer (bottom band, "108 Exploration|Grade 9") are dropped.
* Numbered section headings are entirely bold, >= 12.5 pt, and start with ``4.1`` / ``6.4.2``.
  They often share a PDF block with the paragraph after them, so blocks are split at such lines.
  Unnumbered bold headings >= 14.5 pt ("Revise, Reflect, Refine") also start a section.
* Body text is ~11 pt. Side boxes ("Note", "Ready to Go Beyond", ...) are ~10 pt with a bold
  ~12 pt title, kept as ``box`` units with that title, in the current section.
* Tables: found with PyMuPDF's table finder and emitted as one unit with ``a | b | c`` rows.
  A ``Table N.N:`` caption the finder missed collects the small fragments that follow it.
* Text below 9.6 pt is figure material (captions, axis labels, tick values) and is dropped.
* Typeset fractions/equations extract as scrambled single characters. Such blocks become an
  ``equation_placeholder`` pointing to the printed page, instead of storing garbage.
* Superscripts are written as ``^``: "m s^-2" (the minus sign is kept as printed).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from app.ingestion.cleaner import clean_text, join_lines
from app.ingestion.units import ParsedDocument, Unit

HEADER_MAX_Y = 56.0
FOOTER_MIN_Y = 728.0
FIGURE_TEXT_MAX_PT = 9.6
BOX_TEXT_MAX_PT = 10.6
BOLD_LINE_MIN_PT = 11.5  # an entirely bold line at least this big is a heading or title
SECTION_HEADING_MIN_PT = 12.5
UNNUMBERED_SECTION_MIN_PT = 14.5
CHAPTER_TITLE_MIN_PT = 20.0
TITLE_JOIN_MAX_GAP = 8.0  # "Ready to" / "Go Beyond" are stacked lines of one title

NUMBERED_HEADING = re.compile(r"^(\d+\.\d+(?:\.\d+)?)\s+(.+)$", re.S)
TABLE_CAPTION = re.compile(r"^Table \d+\.\d+")
ACTIVITY = re.compile(r"^Activity \d+\.\d+")
EXAMPLE = re.compile(r"^Example \d+\.\d+")
MATH_FONTS = ("Symbol",)
IGNORED_FONTS = ("Wingdings", "Kokila")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    italic: bool
    math_font: bool
    bbox: tuple[float, float, float, float]


@dataclass
class _Segment:
    """A run of lines with one role: either a single bold title line, or body lines."""

    lines: list[_Line]

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs0, ys0, xs1, ys1 = zip(*(ln.bbox for ln in self.lines), strict=True)
        return (min(xs0), min(ys0), max(xs1), max(ys1))

    @property
    def raw_text(self) -> str:
        return "\n".join(ln.text for ln in self.lines)

    @property
    def text(self) -> str:
        return clean_text(self.raw_text)

    @property
    def flat(self) -> str:
        return join_lines(self.text)

    def _weighted(self, attr: str) -> float:
        total = sum(len(ln.text.strip()) for ln in self.lines) or 1
        return sum(len(ln.text.strip()) for ln in self.lines if getattr(ln, attr)) / total

    @property
    def size(self) -> float:
        sizes: Counter[float] = Counter()
        for ln in self.lines:
            sizes[ln.size] += len(ln.text.strip())
        return sizes.most_common(1)[0][0] if sizes else 0.0

    @property
    def bold(self) -> bool:
        return self._weighted("bold") > 0.6

    @property
    def has_math_font(self) -> bool:
        return any(ln.math_font for ln in self.lines)

    def looks_like_scrambled_math(self) -> bool:
        stripped = [ln.text.strip() for ln in self.lines if ln.text.strip()]
        short = sum(1 for t in stripped if len(t) <= 3)
        return len(stripped) >= 3 and short / len(stripped) >= 0.5


def _line_from_raw(raw: dict[str, Any]) -> _Line | None:
    parts: list[str] = []
    sizes: Counter[float] = Counter()
    n_bold = n_italic = n_total = 0
    math_font = False
    for span in raw["spans"]:
        font = span["font"]
        if any(f in font for f in IGNORED_FONTS):
            continue
        text = span["text"]
        n = len(text.strip())
        if n:
            sizes[round(span["size"], 1)] += n
            n_total += n
            n_bold += n if (span["flags"] & 16 or "Bold" in font) else 0
            n_italic += n if (span["flags"] & 2 or "Italic" in font) else 0
            math_font |= any(m in font for m in MATH_FONTS)
        parts.append(f"^{text.strip()}" if span["flags"] & 1 and n else text)
    if not n_total:
        return None
    return _Line(
        text="".join(parts),
        size=sizes.most_common(1)[0][0],
        bold=n_bold / n_total > 0.8,
        italic=n_italic / n_total > 0.6,
        math_font=math_font,
        bbox=tuple(raw["bbox"]),  # type: ignore[arg-type]
    )


def _segments(block: dict[str, Any]) -> list[_Segment]:
    """Split a block so that every entirely-bold large line is its own segment."""
    segments: list[_Segment] = []
    current: list[_Line] = []
    for raw in block["lines"]:
        line = _line_from_raw(raw)
        if line is None:
            continue
        is_title = line.bold and line.size >= BOLD_LINE_MIN_PT
        if is_title:
            if current:
                segments.append(_Segment(current))
                current = []
            # A title wrapped over two lines stays one segment.
            if (
                segments
                and len(segments[-1].lines)
                and segments[-1].bold
                and segments[-1].size >= BOLD_LINE_MIN_PT
                and not NUMBERED_HEADING.match(line.text.strip())
                and segments[-1].lines[-1].size == line.size
            ):
                segments[-1].lines.append(line)
            else:
                segments.append(_Segment([line]))
        else:
            current.append(line)
    if current:
        segments.append(_Segment(current))
    return segments


def _table_text(table: Any, caption: str | None) -> str:
    rows = [" | ".join((c or "").replace("\n", " ").strip() for c in row) for row in table.extract()]
    body = "\n".join(r for r in rows if r.strip(" |"))
    return f"{caption}\n{body}" if caption else body


def _inside(inner: tuple[float, ...], outer: tuple[float, ...], pad: float = 2.0) -> bool:
    return (
        inner[0] >= outer[0] - pad
        and inner[1] >= outer[1] - pad
        and inner[2] <= outer[2] + pad
        and inner[3] <= outer[3] + pad
    )


def parse_ncert_chapter(path: Path, source_id: str, chapter: str) -> ParsedDocument:
    doc = pymupdf.open(path)
    units: list[Unit] = []
    warnings: list[str] = []
    chapter_title_parts: list[str] = []

    state: dict[str, Any] = {
        "section": "intro",
        "section_title": "",
        "box_title": None,  # title waiting for its box text
        "box_title_bbox": None,
        "last_box_title": None,
        "activity": None,
        "table": None,  # Unit collecting fragments of a table the finder missed
        "last": None,
    }

    def emit(kind: str, text: str, page: int | None, box_title: str | None = None) -> Unit:
        if kind == "paragraph" and state["activity"]:
            text = f"{state['activity']}\n{text}"
            state["activity"] = None
        unit = Unit(
            kind=kind,
            text=text,
            section=state["section"],  # type: ignore[arg-type]
            section_title=state["section_title"] or "Introduction",
            page=page,
            box_title=box_title,
        )
        units.append(unit)
        return unit

    def placeholder(page: int | None) -> None:
        if not (units and units[-1].kind == "equation_placeholder" and units[-1].page == page):
            emit(
                "equation_placeholder",
                f"[Equation or worked calculation shown in the textbook, p. {page}]",
                page,
            )

    def new_section(number: str, title: str) -> None:
        state.update(
            section=number,
            section_title=title,
            box_title=None,
            last_box_title=None,
            table=None,
            last="heading",
        )

    for page in doc:
        label = page.get_label()
        page_no = int(label) if label.isdigit() else None
        page_dict = page.get_text("dict")

        tables = [t for t in page.find_tables().tables if t.row_count >= 2]
        table_boxes = [tuple(t.bbox) for t in tables]
        table_units: list[tuple[float, str]] = [(t.bbox[1], _table_text(t, None)) for t in tables]

        segments: list[_Segment] = []
        for block in page_dict["blocks"]:
            if block["type"] != 0:
                continue
            for seg in _segments(block):
                _, y0, _, y1 = seg.bbox
                if y1 <= HEADER_MAX_Y or y0 >= FOOTER_MIN_Y or not seg.text:
                    continue
                if any(_inside(seg.bbox, tb) for tb in table_boxes):
                    continue
                segments.append(seg)
        segments.sort(key=lambda s: (round(s.bbox[1]), s.bbox[0]))

        # Interleave detected tables at their vertical position.
        items: list[tuple[float, Any]] = [(s.bbox[1], s) for s in segments] + table_units
        items.sort(key=lambda it: it[0])

        for _, item in items:
            if isinstance(item, str):  # a detected table
                caption = None
                if units and units[-1].page == page_no and TABLE_CAPTION.match(units[-1].text):
                    caption = units.pop().text  # caption was emitted just before the table
                state["table"] = None
                emit("paragraph", _table_text_with_caption(item, caption), page_no)
                state["last"] = "table"
                continue

            seg: _Segment = item
            flat = seg.flat

            if seg.size >= CHAPTER_TITLE_MIN_PT:
                if not flat.isdigit() and flat != "Chapter":
                    chapter_title_parts.append(flat)
                state["last"] = "chapter_title"
                continue

            heading = NUMBERED_HEADING.match(flat)
            if seg.bold and seg.size >= SECTION_HEADING_MIN_PT:
                if heading and heading.group(1).startswith(f"{chapter}."):
                    new_section(heading.group(1), heading.group(2).strip())
                    continue
                if seg.size >= UNNUMBERED_SECTION_MIN_PT and not heading:
                    if state["last"] == "heading":
                        state["section_title"] = f"{state['section_title']} {flat}"  # wrapped heading
                    else:
                        new_section(f"{chapter}-{_slug(flat)}"[:32], flat)
                    continue
                if flat.isdigit():
                    continue  # stray page number

            if seg.size < FIGURE_TEXT_MAX_PT:
                if seg.has_math_font or ("=" in flat and seg.looks_like_scrambled_math()):
                    placeholder(page_no)
                state["last"] = "figure"
                continue

            if seg.looks_like_scrambled_math() and (seg.has_math_font or "=" in flat):
                placeholder(page_no)
                state["last"] = "math"
                continue

            if seg.bold and seg.size >= BOLD_LINE_MIN_PT:
                if ACTIVITY.match(flat):
                    state["activity"] = flat
                    state["last"] = "activity"
                elif state["last"] == "activity" and state["activity"] and flat.startswith("("):
                    state["activity"] = f"{state['activity']} {flat}"
                elif (
                    state["last"] == "box_title"
                    and state["box_title"]
                    and seg.bbox[1] - state["box_title_bbox"][3] <= TITLE_JOIN_MAX_GAP
                    and abs(seg.bbox[0] - state["box_title_bbox"][0]) < 40
                ):
                    state["box_title"] = f"{state['box_title']} {flat}"  # title stacked over two lines
                    state["box_title_bbox"] = seg.bbox
                else:
                    state["box_title"], state["box_title_bbox"] = flat, seg.bbox
                    state["last"] = "box_title"
                continue

            if TABLE_CAPTION.match(flat):
                state["table"] = emit("paragraph", flat, page_no)
                state["last"] = "table_caption"
                continue

            if seg.size < BOX_TEXT_MAX_PT and not EXAMPLE.match(flat):
                if state["table"] is not None and state["table"].page == page_no and not state["box_title"]:
                    state["table"].text += f" ; {flat}"  # fragment of a table the finder missed
                    continue
                title = state["box_title"] or state["last_box_title"]
                if title is None and len(flat) <= 40:
                    # An untitled short fragment next to a table caption on this page is a table row.
                    caption = next(
                        (u for u in reversed(units) if u.page == page_no and TABLE_CAPTION.match(u.text)),
                        None,
                    )
                    if caption is not None:
                        caption.text += f" ; {flat}"
                        continue
                title = title or "Side note"
                emit("box", flat, page_no, box_title=title)
                state.update(last_box_title=title, box_title=None, last="box")
                continue

            state["table"] = None
            emit("paragraph", flat, page_no)
            state.update(last_box_title=None, last="paragraph")

    if state["activity"]:
        warnings.append(f"activity title without body: {state['activity']!r}")
    title = " ".join(chapter_title_parts) or None
    for u in units:
        if u.section == "intro":
            u.section_title = title or "Introduction"
    return ParsedDocument(source_id=source_id, units=units, title=title, warnings=warnings)


def _table_text_with_caption(table_text: str, caption: str | None) -> str:
    return f"{caption}\n{table_text}" if caption else table_text
