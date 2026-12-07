"""Server-side citation checks: the server, not the model, decides which citations are valid.

* A citation is valid only if its id is in this request's evidence map.
* Unknown ids are removed from ``citations`` and their inline ``[E7]`` markers are removed from
  every text field shown to the student (answer, premise correction, real-world connection);
  each removal adds a warning.
* Ids cited inline but missing from ``citations`` are added (when valid), so the list matches
  what the student sees.
* Duplicate ids are merged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.retrieval.retriever import RetrievedChunk
from app.schemas.tutor import ResolvedCitation, TutorLLMOutput

INLINE_REF = re.compile(r"\[(E\d{1,2}(?:\s*,\s*E\d{1,2})*)\]")


@dataclass
class CitationCheck:
    answer: str
    premise_correction: str | None
    contemporary_connection: str | None
    citations: list[ResolvedCitation]
    warnings: list[str]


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
        text = INLINE_REF.sub(keep_inline, text)
        return re.sub(r"[ \t]+([.,;:!?])", r"\1", text).strip() or None  # no stray space left behind

    # Every text field the student sees is checked, not only the main answer.
    answer = clean(output.answer_markdown) or ""
    premise = clean(output.premise_correction)
    connection = clean(output.contemporary_connection)

    resolved: dict[str, ResolvedCitation] = {}
    for c in output.citations:
        eid = c.evidence_id.strip().strip("[]")
        if eid not in evidence:
            unknown.add(eid)
            continue
        if eid not in resolved:
            resolved[eid] = resolve(eid, evidence[eid], c.claim.strip())

    shown = "\n".join(x for x in (answer, premise, connection) if x)
    inline_ids = [i.strip() for m in INLINE_REF.finditer(shown) for i in m.group(1).split(",")]
    for eid in inline_ids:
        if eid in evidence and eid not in resolved:
            resolved[eid] = resolve(eid, evidence[eid], "")
            warnings.append(f"citation_added_from_text:{eid}")

    for eid in sorted(unknown):
        warnings.append(f"unknown_citation_removed:{eid}")
    ordered = sorted(resolved.values(), key=lambda r: int(r.evidence_id[1:]))
    return CitationCheck(answer, premise, connection, ordered, warnings)
