# Decision Log

Owner approves engineering decisions. Entries added by the architect record proposals until the owner confirms.

| ID | Date | Decision | Status |
|---|---|---|---|
| D1 | M1 | Stack per `TECHNICAL_ARCHITECTURE.md` §2 (FastAPI, Pydantic v2, SQLAlchemy, Alembic, Postgres+pgvector, Gemini via Google Gen AI SDK, native Python orchestration) | Approved |
| D2 | M1 | Gemini model IDs and 768-dim embeddings are provisional, env-configurable, verified at startup | Approved |
| D3 | M2 | Separate Compose project `biki-academic-ai`, Postgres on 127.0.0.1:5433, named volume; unrelated gateway project untouched | Implemented, verified 2026-12-07 |
| D4 | 2026-12-07 | M2 rejected as incomplete: only DB infrastructure verified | Architect decision |
| D5 | 2026-12-07 | pgvector extension created by the Alembic baseline migration, not manually | Implemented (`428c9c8`) |
| D6 | 2026-12-07 | Pin Python via uv unless all dependencies verify on 3.14 | Superseded: all dependencies run on Python 3.14 (uv), full suite green |
| D7 | 2026-12-07 | `.gitattributes` normalises line endings (`* text=auto eol=lf`) | Implemented (`ea881db`); the index stores LF, Git's CRLF warnings concern the Windows working copy only |
| D8 | 2026-12-07 | Generation model `gemini-3.5-flash-lite` (`GEMINI_MODEL`); `gemini-3.8-flash` kept as `GEMINI_CANDIDATE_MODEL`, diagnostics only, never a fallback, unverified | Approved by owner (remediation brief); implemented `c702460` |
| D9 | 2026-12-07 | Generation retries through the SDK's `HttpRetryOptions` (502/503/504, transport errors); 429 decided from RetryInfo/QuotaFailure; permanent errors never retried; every attempt traced | Approved by owner (remediation brief); implemented `c702460` |
| D10 | 2026-12-07 | Multi-provider generation failover (Groq / GPT-OSS-120B) | Deferred by owner after architecture review |
| D11 | 2026-12-07 | No second embedding provider and no re-embedding; embedding keeps `gemini-embedding-2` at 768 dims | Owner decision |
| D12 | 2026-12-07 | Embedding calls: own bounded retry loop (SDK adds none, verified), circuit breaker, and one request deadline (`TUTOR_REQUEST_DEADLINE_S`, 90 s) per answer | Approved by owner (implementation sequence); implemented in the M5 closing commit |

Project-level decisions D1–D22 with reasons are in `project_context.md` §5 (numbering there is separate).
