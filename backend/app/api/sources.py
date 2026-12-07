"""Source provenance for citation links."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.conversation import SourceOut
from app.schemas.sessions import ErrorResponse
from app.services import source_service

router = APIRouter(prefix="/sources", tags=["sources"])


@router.get(
    "/{source_id}",
    response_model=SourceOut,
    summary="Provenance of a cited source (title, publisher, edition, date as stated, URL, access date)",
    responses={404: {"model": ErrorResponse}},
)
def get_source(source_id: str, db: Annotated[Session, Depends(get_db)]) -> SourceOut:
    return source_service.get_source(db, source_id)
