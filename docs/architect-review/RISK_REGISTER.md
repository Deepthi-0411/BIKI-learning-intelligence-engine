# Risk Register

Updated 2026-12-07. Likelihood/Impact: L/M/H.

| ID | Risk | L | I | Mitigation | Owner | Status |
|---|---|---|---|---|---|---|
| R1 | M2 reported done without backend code, tests or migrations | — | H | Evidence-based review; M2 rejected; closure checklist in MILESTONE_REVIEWS | Architect | OPEN (realised, being corrected) |
| R2 | 48-hour window: M2 slipped, remaining work is large (M4–M6 carry 50 of 60 L1 marks) | H | H | Keep M2 minimal; do not add scope; M3 stays small; prioritise M5/M6 | Owner | OPEN |
| R3 | Gemini model IDs / embedding model / 768 dims unavailable or different | M | H | Env-configurable IDs; startup `models.get` check in M5; verify before migration of vector column | Claude Code | OPEN |
| R4 | `GEMINI_API_KEY` not yet set; quota/rate limits | M | H | Owner supplies key in `backend/.env` before M4; retries, caching of embeddings, eval run budgeting | Owner | OPEN |
| R5 | Python 3.14 wheel incompatibility | M | M | Let uv pin 3.12/3.13; record decision | Claude Code | OPEN |
| R6 | NCERT edition mismatch (2026–27 Ch 4/6 vs assessment names) and content permissions | M | H | Old→new mapping; verify title page, scope and permissions from official sources; do not commit raw PDFs | Claude Code | OPEN |
| R7 | Empty/placeholder docs misreported as complete (SOURCE_INVENTORY, API_DOCUMENTATION were 0 bytes) | M | M | Review checks file sizes; M4 and M9 own them | Architect | OPEN |
| R8 | Secrets leakage (`.env`, Gemini key) | L | H | `.gitignore` verified; `.env` untracked; reviewer checks every diff/`git ls-files` | All | MITIGATED |
| R9 | LF/CRLF churn on Windows | M | L | Add `.gitattributes` (`* text=auto eol=lf`) | Claude Code | OPEN |
| R10 | Port/volume collision with unrelated `self-healing-llm-gateway` project (crash-looping container observed, unrelated) | L | M | Separate Compose name, port 5433, own volume; never touch gateway | All | MITIGATED |
| R11 | Dataset misuse (confidence as correctness, invented labels, mixing with RAG KB) | M | H | Separate tables/retrieval; reviewer checks M3 and Level 2 | Architect | OPEN |
| R12 | Project in OneDrive path: sync locking of `.venv`/`node_modules`/Postgres bind data | M | M | Keep Postgres on Docker named volume (done); exclude `.venv`, `node_modules` from OneDrive sync or place venv outside | Owner | OPEN |
