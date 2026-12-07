"""Section-aware chunking.

Rules (architecture §9):

* A chunk never crosses a section boundary, so its section number and title are exact.
* Units are packed in order up to ``target_tokens``. A unit is never split unless it alone
  exceeds ``max_tokens`` (then it is split at sentence boundaries). This keeps definitions,
  activities, worked examples and tables whole.
* Consecutive chunks of one section overlap by up to ``overlap_tokens``: the last whole
  sentences of the previous chunk are repeated at the start of the next.
* Box units are prefixed with their title ("[Note] ...") so the model sees what kind of text it is.
* Chunk IDs are deterministic: ``{source_id}-s{section}-{seq:03d}``. Re-chunking unchanged input
  gives the same IDs and content hashes, which makes re-ingestion idempotent.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from app.ingestion.cleaner import estimate_tokens
from app.ingestion.units import Unit

DEFAULT_TARGET_TOKENS = 400
DEFAULT_OVERLAP_TOKENS = 60
# A section smaller than this is merged into the next one (e.g. a heading with one line of
# text, or one-line specification sections on ISRO pages). The chunk lists every section.
MIN_SECTION_TOKENS = 100
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(“\"'])")


@dataclass(frozen=True)
class ChunkConfig:
    target_tokens: int = DEFAULT_TARGET_TOKENS
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS

    @property
    def max_tokens(self) -> int:
        return int(self.target_tokens * 1.75)


@dataclass
class Chunk:
    chunk_id: str
    source_id: str
    section: str
    section_title: str
    text: str
    page_start: int | None
    page_end: int | None
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.section_title}\n{self.text}".encode()).hexdigest()


def _unit_text(u: Unit) -> str:
    return f"[{u.box_title}] {u.text}" if u.kind == "box" and u.box_title else u.text


def _sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_END.split(text) if s.strip()]


def _split_long(text: str, max_tokens: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for sentence in _sentences(text):
        candidate = f"{current} {sentence}".strip()
        if current and estimate_tokens(candidate) > max_tokens:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def _tail(text: str, overlap_tokens: int) -> str:
    """The last whole sentences of ``text`` that fit in ``overlap_tokens``."""
    if overlap_tokens <= 0:
        return ""
    picked: list[str] = []
    for sentence in reversed(_sentences(text)):
        if estimate_tokens(" ".join([sentence, *picked])) > overlap_tokens:
            break
        picked.insert(0, sentence)
    return " ".join(picked)


def _section_id_part(section: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", section).strip("-")


def chunk_units(source_id: str, units: list[Unit], config: ChunkConfig = ChunkConfig()) -> list[Chunk]:
    # Group consecutive units by section (sections never interleave in our parsers).
    groups: list[list[Unit]] = []
    for u in units:
        if groups and groups[-1][0].section == u.section:
            groups[-1].append(u)
        else:
            groups.append([u])

    # Merge undersized sections forward (the last one backward).
    def tokens(g: list[Unit]) -> int:
        return estimate_tokens("\n".join(_unit_text(u) for u in g))

    merged: list[list[Unit]] = []
    carry: list[Unit] = []
    for g in groups:
        g = carry + g
        carry = []
        if tokens(g) < MIN_SECTION_TOKENS:
            carry = g
        else:
            merged.append(g)
    if carry:
        if merged:
            merged[-1].extend(carry)
        else:
            merged.append(carry)
    groups = merged

    chunks: list[Chunk] = []
    used_ids: set[str] = set()
    for group in groups:
        section, section_title = group[0].section, group[0].section_title
        covered = list(dict.fromkeys((u.section, u.section_title) for u in group))
        if len(covered) > 1:
            section_title = " / ".join(t for _, t in covered)
        pieces: list[tuple[str, Unit]] = []
        for u in group:
            text = _unit_text(u)
            if estimate_tokens(text) > config.max_tokens:
                pieces.extend((part, u) for part in _split_long(text, config.target_tokens))
            else:
                pieces.append((text, u))

        packs: list[list[tuple[str, Unit]]] = []
        current: list[tuple[str, Unit]] = []
        for piece in pieces:
            size = estimate_tokens("\n".join(t for t, _ in [*current, piece]))
            if current and size > config.target_tokens:
                packs.append(current)
                current = [piece]
            else:
                current.append(piece)
        if current:
            packs.append(current)

        # Fold a tiny trailing pack into the previous one when the result stays under max.
        if len(packs) >= 2:
            last_tokens = estimate_tokens("\n".join(t for t, _ in packs[-1]))
            merged = estimate_tokens("\n".join(t for t, _ in [*packs[-2], *packs[-1]]))
            if last_tokens < config.target_tokens // 4 and merged <= config.max_tokens:
                packs[-2].extend(packs.pop())

        previous_text = ""
        for seq, pack in enumerate(packs, start=1):
            body = "\n".join(t for t, _ in pack)
            overlap = _tail(previous_text, config.overlap_tokens) if seq > 1 else ""
            text = f"{overlap}\n{body}" if overlap else body
            pages = [u.page for _, u in pack if u.page is not None]
            chunk_id = f"{source_id}-s{_section_id_part(section)}-{seq:03d}"
            if chunk_id in used_ids:  # a section label reused later in the document
                chunk_id = f"{chunk_id}-{len(used_ids)}"
            used_ids.add(chunk_id)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    source_id=source_id,
                    section=section,
                    section_title=section_title,
                    text=text,
                    page_start=min(pages) if pages else None,
                    page_end=max(pages) if pages else None,
                    token_count=estimate_tokens(text),
                    metadata={
                        "sections": [s for s, _ in covered],
                        "unit_kinds": sorted({u.kind for _, u in pack}),
                        "box_titles": sorted({u.box_title for _, u in pack if u.box_title}),
                        "has_equation_placeholder": any(u.kind == "equation_placeholder" for _, u in pack),
                        "overlap_tokens": estimate_tokens(overlap) if overlap else 0,
                        "chunk_config": {
                            "target_tokens": config.target_tokens,
                            "overlap_tokens": config.overlap_tokens,
                        },
                    },
                )
            )
            previous_text = body
    return chunks
