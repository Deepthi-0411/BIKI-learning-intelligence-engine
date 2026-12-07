from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LivenessResponse(BaseModel):
    status: Literal["ok"] = "ok"
    app: str
    version: str
    environment: str


class ReadinessChecks(BaseModel):
    database: Literal["ok", "unreachable"]
    pgvector: Literal["ok", "missing", "unknown"]
    migrations: Literal["ok", "not_applied", "unknown"]


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: ReadinessChecks
    pgvector_version: str | None = Field(default=None, description="extversion of the 'vector' extension")
    alembic_revision: str | None = Field(default=None, description="Current Alembic revision in the database")
    error: str | None = Field(
        default=None,
        description="Machine-readable failure reason. Never contains connection details.",
    )
