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


class ModelCheckResult(BaseModel):
    model_id: str = Field(description="Model ID from configuration")
    role: Literal["generation", "embedding", "candidate"] = Field(
        description="candidate = GEMINI_CANDIDATE_MODEL: existence check only, never serves answers"
    )
    ok: bool
    resolved_name: str | None = Field(default=None, description="Name returned by models.get")
    supported_actions: list[str] = []
    error: str | None = None


class ModelsResponse(BaseModel):
    status: Literal["ok", "failed", "pending", "disabled"]
    checked_at: str | None = Field(default=None, description="UTC time of the startup check")
    models: list[ModelCheckResult] = []
