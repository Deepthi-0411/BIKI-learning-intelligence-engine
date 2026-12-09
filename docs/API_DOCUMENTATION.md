# API documentation

The backend is a FastAPI application (`backend/app/main.py`). While it runs, the generated OpenAPI reference is at `http://localhost:8000/docs` (interactive) and `http://localhost:8000/openapi.json`. The browser calls the same paths with an `/api` prefix, which the Vite dev proxy (and `frontend/vercel.json` when deployed) removes.

This page lists every endpoint. The full behaviour of each group is in the detailed guide: [Health endpoints](DETAILED_GUIDE.md#health-endpoints), [Students and sessions API](DETAILED_GUIDE.md#students-and-sessions-api), [Conversation API](DETAILED_GUIDE.md#conversation-api-m6), [Learning intelligence API](DETAILED_GUIDE.md#learning-intelligence-api-level-2) and [Structured AI output](DETAILED_GUIDE.md#structured-ai-output-model--server-interface).

## Endpoints

| Method | Path | Purpose | Status codes |
|---|---|---|---|
| GET | `/health` | Liveness (no database access) | 200 |
| GET | `/health/ready` | Readiness: database, pgvector, migrations | 200, 503 |
| GET | `/health/models` | Startup check of the configured Gemini model IDs | 200 |
| GET | `/students` | The 5 synthetic dataset students | 200 |
| GET | `/students/{student_id}/sessions` | Imported and live sessions, most recent first | 200, 404, 422 |
| POST | `/sessions` | Start a new live session (no history inherited) | 201, 404, 422 |
| GET | `/sessions/{session_id}` | Session metadata | 200, 403, 404, 422 |
| GET | `/sessions/{session_id}/messages` | The conversation timeline | 200, 403, 404, 422 |
| POST | `/sessions/{session_id}/messages` | Send a message; get the grounded tutor reply | 200, 403, 404, 409, 422, 503 |
| GET | `/sessions/{session_id}/diagnostics` | Diagnostics of the latest reply (or `?message_id=`) | 200, 403, 404, 422 |
| GET | `/sources/{source_id}` | Provenance of a cited source | 200, 404, 422 |
| GET | `/students/{student_id}/learning-state` | Level 2: evaluations, concept states, misconceptions, recommendations | 200, 404, 422 |
| GET | `/students/{student_id}/learning-report` | Level 2: learning report with the turns behind each statement | 200, 404, 422 |
| POST | `/sessions/{session_id}/messages/{message_id}/evaluation` | Level 2: evaluate a live student answer | 200, 403, 404, 422, 503 |

## Example: one tutor turn

```http
POST /sessions/STU_003_L20261209100751bee8/messages
Content-Type: application/json

{"student_id": "STU_003", "content": "Why does a rocket move upward?", "mode": "learn",
 "client_message_id": "4f1c2a9e-0d3b-4c55-9a1e-2b7d8c6e1f00"}
```

`200` response (shortened; scores, tokens and latency are illustrative):

```json
{
  "status": "answered",
  "answer": "A rocket pushes hot gas downward, and the gas pushes the rocket upward [E1]. ...",
  "citations": [{"evidence_id": "E1", "chunk_id": "NCERT-9SCI-2026-CH06-s6.6-002", "source_id": "NCERT-9SCI-2026-CH06", "category": "ncert_textbook", "section": "6.6", "page_start": 107, "page_end": 108, "url": "..."}],
  "evidence": [{"evidence_id": "E1", "chunk_id": "NCERT-9SCI-2026-CH06-s6.6-002", "source_id": "NCERT-9SCI-2026-CH06", "category": "ncert_textbook", "score": 0.74, "excerpt": "...", "cited": true}],
  "awaiting_student_attempt": false,
  "hint_level": 0,
  "diagnostics": {"model_requested": "gemini-3.5-flash-lite", "model_used": "gemini-3.5-flash-lite", "latency_ms": {"total": 4100}, "tokens": {"input": 4200, "output": 180}, "warnings": []},
  "message_id": "...", "student_message_id": "...", "replayed": false
}
```

- `mode` is `learn` (default), `challenge` or `research`. `content` is 1–2000 characters. `client_message_id` is chosen by the client; resending it never creates a second message and retries a failed reply.
- `status` is one of `answered`, `clarification_needed`, `insufficient_evidence`, `out_of_scope`, or the retryable `provider_error` / `invalid_output`. Model failures are returned as `200` with one of these statuses, never as an invented answer.

## Errors

Every error uses one envelope, and every response carries an `X-Request-ID` header:

```json
{"error": {"code": "session_read_only", "message": "...", "request_id": "..."}}
```

| Code | HTTP | When |
|---|---|---|
| `student_not_found`, `session_not_found` | 404 | Unknown id |
| `session_student_mismatch` | 403 | The session belongs to another student |
| `validation_error` | 422 | Invalid body or parameters (the input is not echoed) |
| `not_a_student_answer`, `not_an_attempt`, `no_question` | 422 | Evaluation of a message that is not an answer to a tutor question |
| `session_read_only`, `session_closed` | 409 | Writing to an imported or closed session |
| `client_message_id_conflict`, `message_in_progress` | 409 | Same key with different content, or still being answered |
| `model_not_configured` | 503 | No `GEMINI_API_KEY` |
| `evaluation_<kind>` | 503 | The evaluator could not run; nothing was stored |

The contract between the frontend types and these responses is checked by `backend/tests/test_api_contract.py`.
