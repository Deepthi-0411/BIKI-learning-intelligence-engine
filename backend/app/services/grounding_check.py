"""Server-side precision and mode checks on a validated answer. Warnings only, never a refusal.

They make the prompt's grounding and mode rules measurable (``diagnostics.warnings``, read by
``scripts.answer_quality_check`` and the evaluation), without spending a request on a repair or
refusing an answer on a heuristic. Measured on 2026-12-08 (``m6_chat_demo_20261208T150614Z``):
the bus-braking answers cited Newton's first law to NASA although NCERT evidence was present,
a Learn answer put its check question in ``contemporary_connection``, and the Research answer had
none of the labels its prompt asks for.

Checks (each adds one warning):

* ``primary_source_not_cited``: NCERT evidence was given but no NCERT chunk is cited.
* ``law_cited_to_supplementary_only``: a sentence that states a law, definition or formula cites
  only NASA / ISRO evidence while NCERT evidence was given, without attributing it ("according
  to NASA").
* ``uncited_number``: a sentence with a number (outside LaTeX) and no citation.
* ``named_example_not_in_evidence: X``: a rocket, mission or organisation name that no evidence
  block of this request mentions (the prompt forbids naming examples from memory).
* ``connection_uncited``: ``contemporary_connection`` cites no evidence of this request (a NASA /
  ISRO application cites that evidence; an everyday application cites the NCERT law it rests on).
* ``mode_shape: ...``: the answer misses the shape its mode prompt asks for (Learn check
  question, Research sections, Challenge length) or exceeds the mode's word budget.

The checks are heuristics over text: a warning is a pointer for a human or the evaluation, and a
missing warning does not prove an answer correct.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from app.retrieval.retriever import PRIMARY_CATEGORY, RetrievedChunk
from app.schemas.tutor import ResolvedCitation

MARKER = re.compile(r"\[(E\d{1,2}(?:\s*,\s*E\d{1,2})*)\]")
LATEX = re.compile(r"\$\$.+?\$\$|\$[^$\n]+\$", re.S)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?")
LIST_NUMBER = re.compile(r"\d+[.)]?")
LIST_PREFIX = re.compile(r"^(?:#+|\d+[.)]|[-*])\s+")
LAW_WORDS = re.compile(
    r"\b(law of motion|newton's (?:first|second|third) law|states that|is defined as|"
    r"definition|is called|formula|equation)\b",
    re.I,
)
# Names the tutor must not introduce unless the evidence mentions them (case-insensitive).
NAMED_EXAMPLES = (
    "Chandrayaan",
    "Gaganyaan",
    "Mangalyaan",
    "Aditya-L1",
    "PSLV",
    "GSLV",
    "LVM3",
    "SSLV",
    "CE20",
    "Vikas",
    "Apollo",
    "Artemis",
    "Saturn V",
    "Falcon",
    "Starship",
    "Space Shuttle",
    "SpaceX",
    "Voyager",
)
# Word budgets of answer_markdown per mode; the prompts ask for less (see app/prompts/mode_*.md).
# Challenge: a guiding question is asked for in about 60 words, an evaluated attempt in about 120.
WORD_BUDGET = {"learn": 220, "research": 300, "challenge": 130}
# "According to NASA, ..." is the attribution the prompt asks for when only NASA / ISRO evidence
# states a definition, so such a sentence is not flagged as a law cited to supplementary evidence.
ATTRIBUTED = re.compile(
    r"\b(?:according to (?:NASA|ISRO)|(?:NASA|ISRO)(?:'s|\u2019s)? (?:states|says|explains|describes))",
    re.I,
)
RESEARCH_SECTIONS = (
    ("from the textbook", r"from the textbook"),
    ("from NASA / ISRO", r"from nasa\s*/?\s*(?:and\s*|or\s*)?/?\s*isro"),
    ("inference", r"inference"),
    ("open question", r"open question"),
)


def _ids(text: str) -> list[str]:
    return [i.strip() for m in MARKER.finditer(text) for i in m.group(1).split(",")]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text) if s and s.strip()]


def check_grounding(
    *,
    mode: str,
    answer: str,
    connection: str | None,
    citations: Sequence[ResolvedCitation],
    evidence: Mapping[str, RetrievedChunk],
    awaiting_student_attempt: bool = False,
) -> list[str]:
    """Warnings for one answered reply (call it only when the status is ``answered``)."""
    warnings: list[str] = []
    primary_given = any(c.category == PRIMARY_CATEGORY for c in evidence.values())
    guiding = mode == "challenge" and awaiting_student_attempt

    def is_primary(eid: str) -> bool:
        chunk = evidence.get(eid)
        return chunk is not None and chunk.category == PRIMARY_CATEGORY

    # 1. The textbook is the primary source (a Challenge question that withholds the answer may
    # rest on any evidence it cites).
    cites_primary = any(c.category == PRIMARY_CATEGORY for c in citations)
    if primary_given and citations and not guiding and not cites_primary:
        warnings.append("primary_source_not_cited")

    plain = LATEX.sub(" ", answer)
    for sentence in _sentences(plain):
        if LIST_NUMBER.fullmatch(sentence):
            continue  # "1." of a numbered step, split off by the sentence splitter
        ids = _ids(sentence)
        law = LAW_WORDS.search(sentence) and not ATTRIBUTED.search(sentence)
        if primary_given and ids and law and not any(map(is_primary, ids)):
            warnings.append("law_cited_to_supplementary_only")
        body = LIST_PREFIX.sub("", MARKER.sub("", sentence))
        if not ids and NUMBER.search(body) and not sentence.endswith("?"):
            warnings.append("uncited_number")
    warnings = list(dict.fromkeys(warnings))  # one warning per kind

    # 2. Named examples must come from this request's evidence.
    shown = "\n".join(x for x in (answer, connection or "") if x)
    evidence_text = "\n".join(f"{c.title}\n{c.text}" for c in evidence.values()).lower()
    for name in NAMED_EXAMPLES:
        named = re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", shown, re.I)
        if named and name.lower() not in evidence_text:
            warnings.append(f"named_example_not_in_evidence: {name}")

    # 3. The connection beyond the textbook rests on cited evidence: the NASA / ISRO evidence that
    # describes the application, or the NCERT law that explains an everyday one (seat belts).
    if connection and connection.strip():
        connection_ids = _ids(connection)
        if not any(eid in evidence for eid in connection_ids):
            warnings.append("connection_uncited")
        if "?" in connection:
            warnings.append("mode_shape: question_in_connection")

    # 4. The shape each mode prompt asks for.
    words = len(MARKER.sub("", plain).split())
    budget = WORD_BUDGET.get(mode)
    if budget is not None and (mode != "challenge" or guiding) and words > budget:
        warnings.append(f"mode_shape: too_long ({words} words > {budget})")
    if mode == "learn" and "**Check:**" not in answer:
        warnings.append("mode_shape: learn_check_question_missing")
    if mode == "research":
        headings = " ".join(re.findall(r"^\s*#{2,4}\s*(.+)$", answer, re.M)).lower()
        for label, pattern in RESEARCH_SECTIONS:
            if not re.search(pattern, headings):
                warnings.append(f"mode_shape: research_section_missing ({label})")
    return warnings
