"""Offline tests for the academic ingestion pipeline: no network, no API key, no textbook files.

The PDF parser is tested on a small PDF generated here with the same layout conventions as the
NCERT chapters (bold numbered headings, 11 pt body, 10 pt side boxes, printed page labels).
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pymupdf
import pytest

from app.core.config import Settings
from app.ingestion.acquire import AcquisitionError, acquire, read_log
from app.ingestion.chunker import ChunkConfig, chunk_units
from app.ingestion.cleaner import clean_text
from app.ingestion.embedder import EmbeddingError, GeminiEmbedder, document_text, query_text
from app.ingestion.html_parser import parse_html_page
from app.ingestion.manifest import SourceSpec, load_manifest
from app.ingestion.pdf_parser import parse_ncert_chapter
from app.ingestion.units import Unit
from tests.fakes import (
    EMBED_MODEL,
    TEST_KEY,
    HttpError,
    MockGemini,
    daily_quota_exhausted,
    rate_limited,
    unavailable,
)

# --------------------------------------------------------------------------- manifest


def test_manifest_is_valid_and_complete() -> None:
    m = load_manifest()
    ids = [s.source_id for s in m.sources]
    assert len(ids) == len(set(ids)) == 12
    ncert = [s for s in m.sources if s.category == "ncert_textbook"]
    assert {s.chapter for s in ncert} == {"4", "6"}
    for s in m.sources:
        assert s.license_note.strip()
        # A publication date is only recorded where the source states one.
        if s.date_basis == "not_stated":
            assert s.publication_date is None and s.modified_date is None
        if s.format == "pdf":
            assert s.chapter and s.book_pages


def _spec(**overrides: object) -> SourceSpec:
    base = {
        "source_id": "TEST-SRC",
        "title": "Test source",
        "publisher": "Test publisher",
        "date_basis": "not_stated",
        "url": "https://example.org/page.html",
        "format": "html",
        "category": "supplementary_nasa",
        "curriculum_topic": "force_and_laws_of_motion",
        "license_note": "test only",
    }
    return SourceSpec(**{**base, **overrides})


def test_manifest_rejects_bad_dates_and_categories() -> None:
    with pytest.raises(ValueError):
        _spec(publication_date="21 Sept 2010")
    with pytest.raises(ValueError):
        _spec(category="blog")


# --------------------------------------------------------------------------- cleaner


def test_clean_text_normalises_layout_but_keeps_science_symbols() -> None:
    raw = "e" + chr(0xFB03) + "cient  accel-\neration\r" + chr(0xF0B7) + "m s" + chr(0x207B) + chr(0xB2)
    assert clean_text(raw) == "efficient acceleration\nm s" + chr(0x207B) + chr(0xB2)
    assert clean_text("Newton" + chr(0xAD) + "s" + chr(0xA0) + chr(0xA0) + "law") == "Newtons law"
    assert clean_text("F = m " + chr(0xD7) + " a") == "F = m " + chr(0xD7) + " a"


# --------------------------------------------------------------------------- HTML parser

HTML = """<html><head><title>Rockets | Agency</title></head><body>
<nav>Home / Missions / Rockets and much more navigation text</nav>
<main><article>
<h1>What Is a Rocket?</h1>
<div class="share-tools"><p>Share this page with your friends on social media please</p></div>
<p>A rocket is a vehicle that pushes exhaust gas out of its engine at high speed.</p>
<h2>How Does a Rocket Work?</h2>
<p>By Newton's third law, the exhaust pushed backward pushes the rocket forward.</p>
<p>The thrust is 10<sup>6</sup> newtons for a large launch vehicle like this one.</p>
<h2>Discover More Topics</h2>
<p>Link list that is not part of the article content at all, should be dropped.</p>
</article></main></body></html>"""


def test_html_parser_sections_noise_and_superscripts(tmp_path: Path) -> None:
    path = tmp_path / "page.html"
    path.write_text(HTML * 1, encoding="utf-8")
    doc = parse_html_page(path, "TEST-SRC")
    assert doc.title == "What Is a Rocket?"
    texts = [u.text for u in doc.units]
    assert texts[0].startswith("A rocket is a vehicle")
    assert doc.units[0].section == "intro"
    assert [u.section for u in doc.units[1:]] == ["how-does-a-rocket-work"] * 2
    assert "10^6 newtons" in texts[2]
    joined = " ".join(texts)
    assert "Share this page" not in joined and "Link list" not in joined and "navigation" not in joined


def test_html_parser_keeps_content_inside_a_menu_named_wrapper(tmp_path: Path) -> None:
    # ISRO pages wrap the whole article in <div id="menu">; it must not be removed as navigation.
    body = "".join(
        f"<p>Paragraph {i} about the PSLV launch vehicle and its four stages.</p>" for i in range(8)
    )
    path = tmp_path / "isro.html"
    path.write_text(f"<html><body><div id='menu' class='menu'><h1>PSLV</h1>{body}</div></body></html>")
    doc = parse_html_page(path, "TEST-ISRO")
    assert len(doc.units) == 8


# --------------------------------------------------------------------------- PDF parser


def _ncert_like_pdf(path: Path) -> None:
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 40), "Force and Laws of Motion", fontname="helv", fontsize=9)  # running header
    p1.insert_text((72, 110), "6.1 What Is Force?", fontname="hebo", fontsize=13)
    p1.insert_text((72, 140), "A push or a pull on an object is called a force. Forces can", fontsize=11)
    p1.insert_text((72, 154), "change the speed or the direction of motion of an object.", fontsize=11)
    p1.insert_text((72, 200), "Note", fontname="hebo", fontsize=12)
    p1.insert_text((72, 218), "The SI unit of force is the newton (N).", fontsize=10)
    p1.insert_text((72, 780), "94 Exploration|Grade 9", fontsize=9)  # footer
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 110), "6.2 Newton's Third Law of Motion", fontname="hebo", fontsize=13)
    p2.insert_text((72, 140), "To every action there is an equal and opposite reaction.", fontsize=11)
    p2.insert_text((72, 300), "Figure 6.3: a rocket in flight", fontsize=8)  # figure label
    doc.set_page_labels([{"startpage": 0, "prefix": "", "style": "D", "firstpagenum": 94}])
    doc.save(path)


def test_pdf_parser_sections_pages_boxes_and_noise(tmp_path: Path) -> None:
    path = tmp_path / "ch6.pdf"
    _ncert_like_pdf(path)
    doc = parse_ncert_chapter(path, "TEST-NCERT", "6")
    by_kind = [(u.kind, u.section, u.page) for u in doc.units]
    assert by_kind == [
        ("paragraph", "6.1", 94),
        ("box", "6.1", 94),
        ("paragraph", "6.2", 95),
    ]
    first, box, third = doc.units
    assert first.section_title == "What Is Force?"
    assert first.text.startswith("A push or a pull") and "\n" not in first.text  # wrapped lines joined
    assert box.box_title == "Note" and "newton (N)" in box.text
    assert third.section_title == "Newton's Third Law of Motion"
    joined = " ".join(u.text for u in doc.units)
    assert "Exploration|Grade 9" not in joined and "Figure 6.3" not in joined


# --------------------------------------------------------------------------- chunker


def _units(section: str, n: int, sentences: int = 5, page: int = 1) -> list[Unit]:
    # Each unit: `sentences` sentences of ~12 words (~60 estimated tokens per unit).
    return [
        Unit(
            kind="paragraph",
            text=" ".join(
                f"Sentence {section} {i} {s} " + " ".join(f"w{i}y{s}z{j}" for j in range(9)) + "."
                for s in range(sentences)
            ),
            section=section,
            section_title=f"Title {section}",
            page=page + i // 3,
        )
        for i in range(n)
    ]


def test_chunks_respect_sections_size_and_are_deterministic() -> None:
    units = _units("6.1", 12) + _units("6.2", 6)
    config = ChunkConfig(target_tokens=200, overlap_tokens=40)
    a = chunk_units("SRC", units, config)
    b = chunk_units("SRC", units, config)
    assert [(c.chunk_id, c.content_hash) for c in a] == [(c.chunk_id, c.content_hash) for c in b]
    assert len({c.chunk_id for c in a}) == len(a)
    for c in a:
        assert c.metadata["sections"] == [c.section]  # no chunk crosses a section
        assert c.token_count <= config.max_tokens
    assert next(c.chunk_id for c in a if c.section == "6.2") == "SRC-s6.2-001"
    # Overlap: the second chunk of a section starts with the end of the first one.
    first, second = [c for c in a if c.section == "6.1"][:2]
    assert second.metadata["overlap_tokens"] > 0
    assert second.text.split("\n")[0] in first.text
    assert all(c.page_start is not None and c.page_start <= c.page_end for c in a)


def test_small_sections_merge_forward_and_list_both_sections() -> None:
    tiny = [Unit(kind="paragraph", text="Short intro.", section="6.1", section_title="Intro")]
    chunks = chunk_units("SRC", tiny + _units("6.2", 3), ChunkConfig(target_tokens=400, overlap_tokens=0))
    assert len(chunks) == 1
    assert chunks[0].metadata["sections"] == ["6.1", "6.2"]
    assert chunks[0].section_title == "Intro / Title 6.2"


def test_box_units_keep_their_title_and_oversized_units_are_split() -> None:
    box = Unit(kind="box", text="Mass is not weight.", section="4.1", section_title="T", box_title="Note")
    long_text = " ".join(f"Sentence number {i} about uniform motion along a line." for i in range(120))
    long_unit = Unit(kind="paragraph", text=long_text, section="4.1", section_title="T")
    chunks = chunk_units("SRC", [box, long_unit], ChunkConfig(target_tokens=300, overlap_tokens=0))
    assert chunks[0].text.startswith("[Note] Mass is not weight.")
    assert len(chunks) > 1
    assert all(c.token_count <= ChunkConfig(target_tokens=300).max_tokens for c in chunks)


def test_changing_text_changes_only_that_chunks_hash() -> None:
    units = _units("6.1", 6) + _units("6.2", 6)
    before = {c.chunk_id: c.content_hash for c in chunk_units("SRC", units)}
    units[-1].text = units[-1].text.replace("w5y0", "changed")
    after = {c.chunk_id: c.content_hash for c in chunk_units("SRC", units)}
    assert before.keys() == after.keys()
    changed = [k for k in before if before[k] != after[k]]
    assert changed and all("s6.2" in k for k in changed)


# --------------------------------------------------------------------------- embedder


def _embedder(api: MockGemini | None = None, cache: Path | None = None) -> GeminiEmbedder:
    return GeminiEmbedder(
        Settings(app_env="test", gemini_api_key=TEST_KEY, gemini_embedding_retry_initial_delay_s=0),
        client=api or MockGemini(),
        cache_path=cache,
        sleep=lambda _s: None,
    )


def test_embedder_prefixes_documents_and_queries_in_batches_of_16(tmp_path: Path) -> None:
    api = MockGemini()
    e = _embedder(api, tmp_path / "cache.jsonl")
    vectors = e.embed_documents([(f"T{i}", f"text {i}") for i in range(20)])
    assert len(vectors) == 20 and all(len(v) == 768 for v in vectors)
    assert [len(t) for t in api.calls()] == [16, 4]  # one Content per text, BATCH_SIZE per request
    first = api.embed_requests[0]
    assert first["model"] == EMBED_MODEL and first["dims"] == 768
    assert first["texts"][0] == document_text("T0", "text 0") == "title: T0 | text: text 0"
    assert first["timeout_s"] == Settings().gemini_embedding_timeout_s
    assert abs(sum(x * x for x in vectors[0]) - 1.0) < 1e-9  # L2-normalised

    e.embed_query("why do rockets work in space?")
    assert api.calls()[-1] == [query_text("why do rockets work in space?")]
    assert api.calls()[-1][0].startswith("task: search result | query: ")
    e.embed_queries(["rocket thrust", "ISRO example"])
    assert api.calls()[-1] == [query_text("rocket thrust"), query_text("ISRO example")]  # one request


def test_embedder_cache_separates_documents_and_queries_and_avoids_repeat_calls(tmp_path: Path) -> None:
    cache = tmp_path / "cache.jsonl"
    first = _embedder(cache=cache)
    v1 = first.embed_documents([("T", "inertia")])
    api = MockGemini()
    second = _embedder(api, cache)
    assert second.embed_documents([("T", "inertia")]) == v1
    assert api.embed_requests == [] and second.api_calls == 0 and second.last_call.cache_hit
    # The same words as a query have a different prefix: not served from the document cache.
    second.embed_query("inertia")
    assert len(api.embed_requests) == 1 and second.last_call.cache_hit is False
    # embed_uncached always asks the API and never writes the cache.
    second.embed_uncached([document_text("T", "inertia")])
    assert len(api.embed_requests) == 2 and len(cache.read_text(encoding="utf-8").splitlines()) == 2


def test_embedder_retries_transient_errors_only() -> None:
    e = _embedder(MockGemini(embed_failures=[rate_limited(), unavailable()]))
    assert len(e.embed_query("force")) == 768
    assert e.api_calls == 1 and e.last_call.attempts == 3

    with pytest.raises(EmbeddingError, match="400"):
        _embedder(MockGemini(embed_failures=[HttpError(400, "INVALID_ARGUMENT")])).embed_query("force")
    with pytest.raises(EmbeddingError) as err:
        _embedder(MockGemini(embed_failures=[rate_limited()] * 4)).embed_query("force")
    assert err.value.kind == "rate_limited" and err.value.attempts == 4
    with pytest.raises(EmbeddingError) as err:
        _embedder(MockGemini(embed_failures=[daily_quota_exhausted()])).embed_query("force")
    assert err.value.kind == "quota_exhausted" and err.value.attempts == 1  # a daily quota is not retried


def test_embedder_rejects_wrong_count_or_dimension() -> None:
    with pytest.raises(EmbeddingError, match="received 1"):
        _embedder(MockGemini(drop_one=True)).embed(["a", "b"])
    with pytest.raises(EmbeddingError, match="dimensions"):
        _embedder(MockGemini(dim=1024)).embed(["a"])


def test_embedder_needs_a_key() -> None:
    with pytest.raises(EmbeddingError) as err:
        GeminiEmbedder(Settings(app_env="test", gemini_api_key=None))
    assert err.value.kind == "not_configured"


# --------------------------------------------------------------------------- acquisition


def test_acquire_logs_provenance_and_skips_unchanged_files(tmp_path: Path) -> None:
    hits: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(str(request.url))
        return httpx.Response(
            200,
            content=b"<html><body>ok</body></html>",
            headers={
                "content-type": "text/html; charset=utf-8",
                "last-modified": "Tue, 01 Jul 2025 00:00:00 GMT",
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    log = tmp_path / "acquisition.json"
    spec = _spec()
    entry = acquire(spec, client, raw_dir=tmp_path, log_path=log)
    assert (tmp_path / "TEST-SRC.html").exists()
    assert entry.http_last_modified and len(entry.sha256) == 64
    assert read_log(log)["TEST-SRC"] == entry
    acquire(spec, client, raw_dir=tmp_path, log_path=log)
    assert len(hits) == 1  # second call used the local copy
    assert json.loads(log.read_text())["TEST-SRC"]["url"] == "https://example.org/page.html"


def test_acquire_rejects_unexpected_content_type(tmp_path: Path) -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "text/html"}))
    )
    with pytest.raises(AcquisitionError, match="expected application/pdf"):
        acquire(_spec(format="pdf", chapter="6"), client, raw_dir=tmp_path, log_path=tmp_path / "a.json")
