# Requirements Traceability

Status key: VERIFIED · IMPLEMENTED — UNVERIFIED · PARTIAL · MISSING · BLOCKED · NOT APPLICABLE.
Last synchronised: 2026-12-07 against the actual repository. Source of requirements: `docs/ASSESSMENT_ANALYSIS.md` and the assessment PDF (to be line-checked again in M9).

## Scoring map (Level 1 = 60)

| Criterion | Marks | Milestone | Status |
|---|---:|---|---|
| Multi-turn and context | 20 | M6 (needs M3, M5) | MISSING |
| Academic retrieval and accuracy | 15 | M4, M5 | MISSING |
| Contemporary knowledge and citations | 10 | M4, M5 | MISSING |
| Reliability and evaluation | 10 | M8 (failure paths from M2/M5) | MISSING |
| Architecture and functional UI | 5 | M1, M2, M7 | PARTIAL (design documented; no running code) |

## Requirement-level status

| Requirement | Milestone | Status | Evidence |
|---|---|---|---|
| Assessment resources preserved | M1 | VERIFIED | Three files present at specified paths and committed |
| Architecture, roadmap, assessment analysis | M1 | VERIFIED | Three committed non-empty docs |
| Source inventory | M4 | MISSING | `SOURCE_INVENTORY.md` is 0 bytes |
| API documentation | M9 | MISSING | `API_DOCUMENTATION.md` is 0 bytes |
| Secrets excluded from Git | M1/M2 | VERIFIED | `.gitignore` covers `.env`; `.env` not in `git status` |
| Local execution (Docker Postgres + pgvector) | M2 | VERIFIED (DB only) | Healthy container, vector 0.8.7 |
| Isolated Docker project | M2 | VERIFIED | Compose project `biki-academic-ai`, port 5433 |
| FastAPI app, `/health`, `/health/ready` | M2 | MISSING | No Python files |
| SQLAlchemy / Alembic / schema | M2 | MISSING | Empty `alembic/`, DB has no tables |
| Backend tests | M2 | MISSING | Empty `tests/` |
| Env-configurable model IDs | M2/M5 | MISSING | No config module; `.env.example` empty |
| Student dataset import (5/10/50) | M3 | MISSING | JSON present (source of truth), not loaded |
| Student/session APIs | M3 | MISSING | — |
| NCERT edition mapping (old → 2026–27 Ch 4 / Ch 6) | M4 | PARTIAL | Documented in M1; official-source verification pending |
| Ingestion, chunking, embeddings, pgvector retrieval | M4 | MISSING | — |
| Gemini integration, grounded RAG, citation validation | M5 | MISSING | No API key yet recorded as set |
| Multi-turn engine, rocket-chain demo | M6 | MISSING | — |
| React + TS UI per PNG | M7 | MISSING | No `frontend/` |
| Nine L1 scenarios; direct vs RAG; P50/P95 | M8 | MISSING | — |
| README, demo, AI declaration, GCP discussion | M9 | MISSING | `README.md` is 0 bytes |
| Level 2 (6 scenarios, 40 marks) | post-L1 | NOT APPLICABLE yet | Architecture reserves tables; none created |
