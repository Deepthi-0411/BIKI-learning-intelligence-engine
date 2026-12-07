# Architecture Review

## Review 2026-12-07 (post-M2 attempt)

### Verdict on the approved design
`docs/TECHNICAL_ARCHITECTURE.md` (13 sections: components, request flow, context strategy, prompts, structured outputs, data model, API surface, ingestion, frontend, reliability, evaluation, GCP path) remains the baseline. No architecture change is requested at this point. Stack unchanged: React/TS/Vite, FastAPI, Pydantic v2, SQLAlchemy, Alembic, Gemini via Google Gen AI SDK, PostgreSQL + pgvector, PyMuPDF/BeautifulSoup, Docker, native Python orchestration.

### Observations from the actual repository
1. **Design is ahead of implementation.** The scaffold directories map correctly to the architecture (`api, core, database, ingestion, models, prompts, retrieval, schemas, services, evaluation, scripts`), but contain no code.
2. **Infrastructure matches design:** pgvector/pg16, loopback-only port 5433, named volume, healthcheck, isolated Compose project.
3. **Schema reproducibility gap:** `vector` exists in the DB but through manual action. The Alembic baseline migration must own `CREATE EXTENSION`.
4. **Python version risk:** the host runs Python 3.14.4. Verify psycopg, pydantic-core, pgvector, google-genai and PyMuPDF wheels for 3.14 before locking; otherwise let uv pin 3.12/3.13. Record the result in DECISION_LOG.
5. **Configuration:** model IDs (`gemini-3.8-flash`, `gemini-embedding-2`, 768 dims) must stay env-driven and are unverified until M5's startup `models.get` check. Embedding dimension is baked into the vector column; changing it requires a migration, so confirm supported dimensions before creating the migration (decide in M2 or defer the embedding table's column creation to M4 — recommended: create it in M2 as 768 and re-migrate if verification fails).
6. **Compose coupling:** healthcheck has hardcoded identifiers; see MILESTONE_REVIEWS C-1.

### Standing design constraints (reviewer will check each milestone)
- Student-interaction data and academic knowledge base never share tables or retrieval.
- Imported historical sessions are read-only; live sessions are separate (409 on write).
- Confidence is never treated as correctness; no invented mastery labels.
- Diagnostics shown in UI come from real backend execution.
- Mocked and real-model eval results are stored separately.
- No restricted textbook content redistributed; raw sources stay out of Git (`data/raw/*` ignored).

### Open architecture questions for the owner
- Python version policy (see item 4).
- Embedding column dimension timing (item 5).
