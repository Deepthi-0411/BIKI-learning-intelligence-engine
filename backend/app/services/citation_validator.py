r"""Server-side citation checks: the server, not the model, decides which citations are valid.

* A citation is valid only if its id is in this request's evidence map.
* Unknown ids are removed from ``citations`` and their inline ``[E7]`` markers are removed from
  every text field shown to the student (answer, premise correction, real-world connection,
  clarification question);
  each removal adds a warning.
* Ids cited inline but missing from ``citations`` are added (when valid), so the list matches
  what the student sees.
* Duplicate ids are merged.
* Marker variants are normalised first, so no form escapes the check: GPT-OSS models tend to
  write their native ``【E1】`` / ``【E1†L3-L5】`` style, doubled ``[[E1]]`` or spaced ``[ E1 ]``
  despite the prompt (seen live on 2026-12-07 and 2026-12-08); all become ``[E1]``. Any other
  ``【…】`` marker cannot be checked against the evidence and is removed with a warning.
* Claim annotations are removed from the student-facing text: GPT-OSS sometimes copies the
  ``claim`` it writes in ``citations`` into the answer as ``[claim: ...]`` right before the marker
  (seen live on 2026-12-07: ``reaction [claim: Newton's third law ...][E3]``). Only that labelled
  form is matched, so ordinary brackets, LaTeX ``\[ ... \]`` and citation markers are untouched.
  Each removal adds a warning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.retrieval.retriever import RetrievedChunk
from app.schemas.tutor import ResolvedCitation, TutorLLMOutput

INLINE_REF = re.compile(r"\[(E\d{1,2}(?:\s*,\s*E\d{1,2})*)\]")
_IDS = r"(E\d{1,2}(?:\s*,\s*E\d{1,2})*)"
# U+3010 / U+3011 are the lenticular brackets, U+2020 the dagger GPT-OSS puts before a line range.
LENTICULAR_REF = re.compile("\u3010" + r"\s*" + _IDS + r"\s*(?:" + "\u2020" + "[^\u3011]*)?\u3011")
DOUBLE_BRACKET_REF = re.compile(r"\[\[\s*" + _IDS + r"\s*\]\]")  # [[E1]]
SPACED_REF = re.compile(r"\[\s+" + _IDS + r"\s*\]|\[" + _IDS + r"\s+\]")  # [ E1 ], [E1 ]
OTHER_LENTICULAR = re.compile("\u3010[^\u3010\u3011]{0,80}\u3011")  # any other lenticular marker


def normalise_markers(text: str) -> tuple[str, int]:
    """Canonical ``[E1]`` markers; returns the text and how many unverifiable markers were removed."""
    text = LENTICULAR_REF.sub(r"[\1]", text)
    text = DOUBLE_BRACKET_REF.sub(r"[\1]", text)
    text = SPACED_REF.sub(lambda m: f"[{m.group(1) or m.group(2)}]", text)
    text, removed = OTHER_LENTICULAR.subn("", text)
    return text, removed


# Horizontal space, including the no-break spaces GPT-OSS puts before markers.
_SPACE = " \t\u00a0\u202f"
# "[claim: ...]", "[Claims - ...]", "(claim: ...)" on one line, with the space before it.
CLAIM_ANNOTATION = re.compile(
    "["
    + _SPACE
    + "]*"
    + r"(?:\[\s*claims?\s*[:\-"
    + "\u2013"
    + r"]\s*[^\[\]\n]{0,300}\]|\(\s*claims?\s*:\s*[^()\n]{0,300}\))",
    re.IGNORECASE,
)


def strip_claim_annotations(text: str) -> tuple[str, int]:
    """Remove ``[claim: ...]`` annotations; returns the text and how many were removed.

    The space before an annotation is kept when a citation marker follows (``reaction [E3]``) or a
    word follows (two words stay apart); before punctuation or a line end it is dropped.
    """

    def replace(m: re.Match[str]) -> str:
        found = m.group(0)
        pre = found[: len(found) - len(found.lstrip(_SPACE))]
        following = m.string[m.end() : m.end() + 1]
        return pre if following == "[" or (following.isalnum() and pre) else ""

    return CLAIM_ANNOTATION.subn(replace, text)


@dataclass
class CitationCheck:
    answer: str
    premise_correction: str | None
    contemporary_connection: str | None
    citations: list[ResolvedCitation]
    warnings: list[str]
    clarification_question: str | None = None


def resolve(evidence_id: str, chunk: RetrievedChunk, claim: str) -> ResolvedCitation:
    return ResolvedCitation(
        evidence_id=evidence_id,
        chunk_id=chunk.chunk_id,
        source_id=chunk.source_id,
        category=chunk.category,
        title=chunk.title,
        publisher=chunk.publisher,
        chapter=chunk.chapter,
        section=chunk.section,
        section_title=chunk.section_title,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        url=chunk.url,
        published=chunk.publication_date,
        claim=claim,
    )


def validate_citations(output: TutorLLMOutput, evidence: dict[str, RetrievedChunk]) -> CitationCheck:
    warnings: list[str] = []
    unknown: set[str] = set()

    def keep_inline(match: re.Match[str]) -> str:
        ids = [i.strip() for i in match.group(1).split(",")]
        valid = [i for i in ids if i in evidence]
        unknown.update(i for i in ids if i not in evidence)
        return f"[{', '.join(valid)}]" if valid else ""

    def clean(text: str | None) -> str | None:
        if text is None:
            return None
        text, removed = normalise_markers(text)
        if removed:
            warnings.append(f"unverifiable_citation_marker_removed:{removed}")
        text, claims = strip_claim_annotations(text)
        if claims:
            warnings.append(f"claim_annotation_removed:{claims}")
        text = INLINE_REF.sub(keep_inline, text)
        # No stray space before punctuation where a marker or annotation was removed.
        return re.sub("[" + _SPACE + r"]+([.,;:!?])", r"\1", text).strip() or None

    # Every text field the student sees is checked, not only the main answer.
    answer = clean(output.answer_markdown) or ""
    premise = clean(output.premise_correction)
    connection = clean(output.contemporary_connection)
    clarification = clean(output.clarification_question)

    resolved: dict[str, ResolvedCitation] = {}
    for c in output.citations:
        eid = c.evidence_id.strip().strip("[]")
        if eid not in evidence:
            unknown.add(eid)
            continue
        if eid not in resolved:
            resolved[eid] = resolve(eid, evidence[eid], c.claim.strip())

    shown = "\n".join(x for x in (answer, premise, connection, clarification) if x)
    inline_ids = [i.strip() for m in INLINE_REF.finditer(shown) for i in m.group(1).split(",")]
    for eid in inline_ids:
        if eid in evidence and eid not in resolved:
            resolved[eid] = resolve(eid, evidence[eid], "")
            warnings.append(f"citation_added_from_text:{eid}")

    for eid in sorted(unknown):
        warnings.append(f"unknown_citation_removed:{eid}")
    ordered = sorted(resolved.values(), key=lambda r: int(r.evidence_id[1:]))
    return CitationCheck(answer, premise, connection, ordered, warnings, clarification)
