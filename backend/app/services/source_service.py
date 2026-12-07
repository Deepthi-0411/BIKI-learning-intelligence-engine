"""Source provenance for citation links (``GET /sources/{source_id}``)."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import not_found
from app.models import KnowledgeChunk, Source
from app.schemas.conversation import SourceOut


def get_source(db: Session, source_id: str) -> SourceOut:
    source = db.get(Source, source_id)
    if source is None:
        raise not_found("source", source_id)
    chunk_count = db.scalar(select(func.count()).where(KnowledgeChunk.source_id == source_id)) or 0
    return SourceOut(
        source_id=source.source_id,
        title=source.title,
        publisher=source.publisher,
        edition=source.edition,
        publication_date=source.publication_date,
        date_basis=(source.source_metadata or {}).get("date_basis"),
        chapter=source.chapter,
        url=source.url,
        access_date=source.access_date,
        category=source.category,
        license_note=source.license_note,
        curriculum_topic=source.curriculum_topic,
        chunk_count=chunk_count,
    )
