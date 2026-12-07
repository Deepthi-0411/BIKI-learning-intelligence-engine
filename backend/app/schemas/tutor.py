"""Tutor contracts: what the model must return, and what the service returns to callers.

The model's output schema (``LLM_OUTPUT_JSON_SCHEMA``) uses only required plain fields; an empty
string means "none". This keeps to the simplest subset of JSON Schema that structured output
supports. ``TutorLLMOutput`` validates it and turns empty strings into ``None``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Mode = Literal["learn", "challenge", "research"]
LLMStatus = Literal["answered", "clarification_needed", "insufficient_evidence", "out_of_scope"]
TutorStatus = Literal[
    "answered",
    "clarification_needed",
    "insufficient_evidence",
    "out_of_scope",
    "provider_error",
    "invalid_output",
]
EVIDENCE_ID_PATTERN = r"^E[1-9][0-9]?$"

LLM_OUTPUT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": list(LLMStatus.__args__)},  # type: ignore[attr-defined]
        "answer_markdown": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "evidence_id": {
                        "type": "string",
                        "description": "An id from the evidence blocks, e.g. E2",
                    },
                    "claim": {"type": "string", "description": "What this evidence supports, in a few words"},
                },
                "required": ["evidence_id", "claim"],
            },
        },
        "premise_correction": {
            "type": "string",
            "description": "Empty string if the question has no false premise",
        },
        "clarification_question": {
            "type": "string",
            "description": "Empty string unless status is clarification_needed",
        },
        "hint_level": {
            "type": "integer",
            "description": "Challenge mode: hints given so far (0-3); otherwise 0",
        },
        "awaiting_student_attempt": {
            "type": "boolean",
            "description": "Challenge mode: waiting for the student's try",
        },
        "contemporary_connection": {
            "type": "string",
            "description": "How a real-world example links to the concept, or empty",
        },
    },
    "required": [
        "status",
        "answer_markdown",
        "citations",
        "premise_correction",
        "clarification_question",
        "hint_level",
        "awaiting_student_attempt",
        "contemporary_connection",
    ],
}


class LLMCitation(BaseModel):
    evidence_id: str
    claim: str = ""


class TutorLLMOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: LLMStatus
    answer_markdown: str
    citations: list[LLMCitation] = []
    premise_correction: str | None = None
    clarification_question: str | None = None
    hint_level: int = Field(default=0, ge=0, le=3)
    awaiting_student_attempt: bool = False
    contemporary_connection: str | None = None

    @field_validator("premise_correction", "clarification_question", "contemporary_connection")
    @classmethod
    def _empty_is_none(cls, v: str | None) -> str | None:
        return v.strip() or None if isinstance(v, str) else v


# ----------------------------------------------------------------------------- service output


class ResolvedCitation(BaseModel):
    evidence_id: str
    chunk_id: str
    source_id: str
    category: str
    title: str
    publisher: str
    chapter: str | None
    section: str | None
    section_title: str | None
    page_start: int | None
    page_end: int | None
    url: str
    published: str | None = Field(description="Publication date exactly as the source states it, or null")
    claim: str


class EvidenceItem(BaseModel):
    evidence_id: str
    chunk_id: str
    source_id: str
    category: str
    score: float
    excerpt: str
    cited: bool


class TokenCounts(BaseModel):
    input: int | None = None
    output: int | None = None
    thoughts: int | None = None


class RetrievalDiagnostics(BaseModel):
    query: str = Field(description="The main retrieval query (the rewritten one when a rewrite was used)")
    queries: list[str] = Field(
        default=[],
        description="Every text searched: the rewritten query and, if different, the student's words",
    )
    top_k: int
    threshold: float
    best_score: float | None
    candidates: int
    kept: int
    grounded: bool


class EmbeddingDiagnostics(BaseModel):
    model: str
    cache_hit: bool = Field(
        default=False, description="Query vector came from the on-disk cache (no request)"
    )
    attempts: int = Field(default=0, description="HTTP requests sent to the embedding API for this answer")
    error_category: str | None = None
    status_code: int | None = None
    breaker_state: str = Field(description="Embedding circuit breaker after this call: closed/open/half_open")


class RewriteDiagnostics(BaseModel):
    """How the retrieval query was formed from the student's message and the session history."""

    method: Literal["not_needed", "self_contained", "rewritten", "fallback"] = Field(
        description="not_needed: no history; self_contained: the model kept the message; rewritten: the "
        "model's standalone query; fallback: previous student turn + message (rewrite failed)"
    )
    original: str
    query: str = Field(description="The text actually embedded for retrieval")
    fallback_reason: str | None = None
    model_used: str | None = None
    attempts: int = 0
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class TutorDiagnostics(BaseModel):
    model_requested: str = Field(description="Configured generation model (GEMINI_MODEL)")
    model_used: str | None = Field(
        description="Model ID in the request URL of the last attempt; differs from model_requested only "
        "when GEMINI_FALLBACK_MODEL was used. Null if no request was sent"
    )
    fallback_used: bool = False
    model_version: str | None = Field(description="Model version reported in the API response body")
    response_id: str | None = Field(default=None, description="responseId of the answer's generation call")
    http_status: int | None = Field(default=None, description="HTTP status of the last attempt")
    attempts: int = Field(default=0, description="HTTP requests sent to the generation API, all calls")
    attempt_log: list[dict[str, Any]] = Field(
        default=[], description="Per attempt: model, status, latency_ms, server_timing, error"
    )
    server_timing: str | None = Field(default=None, description="Server-Timing header of the last response")
    error_category: str | None = Field(
        default=None, description="Error kind of the failed stage, e.g. unavailable, deadline_exceeded"
    )
    failed_stage: Literal["embedding", "generation"] | None = Field(
        default=None, description="Which call failed when status is provider_error"
    )
    retry_after_s: float | None = Field(default=None, description="From a 429 RetryInfo, when given")
    embedding_model: str
    embedding: EmbeddingDiagnostics | None = None
    rewrite: RewriteDiagnostics | None = None
    history_turns: int = Field(default=0, description="Earlier messages of this session given to the model")
    deadline_s: float | None = Field(
        default=None, description="Request time budget (TUTOR_REQUEST_DEADLINE_S)"
    )
    latency_ms: dict[str, float | None]
    tokens: TokenCounts
    retrieval: RetrievalDiagnostics
    prompt_version: str
    repair_attempted: bool = False
    retries: int = Field(default=0, description="attempts minus logical calls (retries inside calls)")
    provider_error: str | None = None
    finish_reason: str | None = None
    warnings: list[str] = []


class TutorAnswer(BaseModel):
    mode: Mode
    status: TutorStatus
    answer: str
    premise_correction: str | None = None
    clarification_question: str | None = None
    contemporary_connection: str | None = None
    hint_level: int = 0
    awaiting_student_attempt: bool = False
    citations: list[ResolvedCitation] = []
    evidence: list[EvidenceItem] = []
    diagnostics: TutorDiagnostics
