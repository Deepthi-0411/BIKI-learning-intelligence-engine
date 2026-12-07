# Decision Log

Owner approves engineering decisions. Entries added by the architect record proposals until the owner confirms.

| ID | Date | Decision | Status |
|---|---|---|---|
| D1 | M1 | Stack per `TECHNICAL_ARCHITECTURE.md` §2 (FastAPI, Pydantic v2, SQLAlchemy, Alembic, Postgres+pgvector, Gemini via Google Gen AI SDK, native Python orchestration) | Approved |
| D2 | M1 | Gemini model IDs and 768-dim embeddings are provisional, env-configurable, verified at startup | Approved |
| D3 | M2 | Separate Compose project `biki-academic-ai`, Postgres on 127.0.0.1:5433, named volume; unrelated gateway project untouched | Implemented, verified 2026-12-07 |
| D4 | 2026-12-07 | M2 rejected as incomplete: only DB infrastructure verified | Architect decision |
| D5 | 2026-12-07 | PROPOSED: pgvector extension created by the Alembic baseline migration, not manually | Awaiting owner |
| D6 | 2026-12-07 | PROPOSED: pin Python via uv (3.12 or 3.13) unless all dependencies verify on 3.14 | Awaiting owner |
| D7 | 2026-12-07 | PROPOSED: add `.gitattributes` to normalise line endings | Awaiting owner |
