"""Parse + chunk one manifest source from its downloaded file. No network, no database."""

from __future__ import annotations

from pathlib import Path

from app.ingestion.acquire import RAW_DIR
from app.ingestion.chunker import Chunk, ChunkConfig, chunk_units
from app.ingestion.html_parser import parse_html_page
from app.ingestion.manifest import SourceSpec
from app.ingestion.pdf_parser import parse_ncert_chapter
from app.ingestion.units import ParsedDocument


class MissingSourceFile(Exception):
    pass


def parse_source(spec: SourceSpec, raw_dir: Path = RAW_DIR) -> ParsedDocument:
    path = raw_dir / spec.raw_filename
    if not path.exists():
        raise MissingSourceFile(f"{path} not found; run `uv run python -m scripts.acquire_sources` first")
    if spec.format == "pdf":
        if spec.chapter is None:
            raise ValueError(f"{spec.source_id}: a PDF chapter source needs `chapter`")
        return parse_ncert_chapter(path, spec.source_id, spec.chapter)
    return parse_html_page(path, spec.source_id)


def build_chunks(
    spec: SourceSpec, config: ChunkConfig, raw_dir: Path = RAW_DIR
) -> tuple[ParsedDocument, list[Chunk]]:
    parsed = parse_source(spec, raw_dir)
    return parsed, chunk_units(spec.source_id, parsed.units, config)
