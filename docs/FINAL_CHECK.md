# Final pre-deployment check (2026-12-09)

Checked against the assessment requirements as summarised in `docs/ASSESSMENT_ANALYSIS.md` §2 (the PDF itself is kept out of the repository). The score is my estimate on the assessment's own mark scheme, based on the evidence listed; it is not an official grade.

## 1. Build and run checks (run today)

| Check | Result |
|---|---|
| Backend tests (pytest, real Postgres, providers mocked) | **400 passed**, 4 skipped (live tests, opt-in) |
| Backend lint / format (ruff) | Clean / 137 files formatted |
| Migrations | At head `0004_learning_intelligence`; `alembic check`: no drift |
| Frontend type check, lint (oxlint, 0 warnings), prettier, production build | All pass |
| Running app | `/health/ready`: database, pgvector 0.8.7, migrations ok; UI loads and calls the real backend |
| Secrets in tracked files | None (only a fake test key); `.env` git-ignored; restricted PDFs and raw textbooks git-ignored |

## 2. Score against the assessment mark scheme

| Area (marks) | Estimate | Evidence | What costs marks |
|---|---:|---|---|
| Multi-turn and context (20) | **17** | Isolated sessions, history rules (8 messages, same mode), follow-up rewrite, clarification, false-premise correction, provider error ≠ missing evidence; benchmark multi-turn 3/4, status 24/24 | Vague first turn ("How does it work?") can pass τ and get answered (MT4 t1) |
| Academic retrieval and accuracy (15) | **13** | NCERT 2026-27 Ch 4 + Ch 6 acquired with metadata; hybrid search, τ calibrated; 21/21 answered turns cite the expected source, 21/21 valid citations | First-law passage sometimes missed (CK2); D48 second chance targets it but the benchmark has not been rerun since |
| Contemporary knowledge and citations (10) | **8** | Dated ISRO / NASA documents, attributed and kept apart from textbook content, curriculum link explained, off-topic refused | Contemporary cases 1/2; NASA pages show no date |
| Reliability and evaluation (10) | **8** | Request budget, timeouts, schema validation, injection-safe evidence, logging; 9-case benchmark written first and hash-pinned, RAG vs direct, P50/P95, real and mocked runs separate | Each case run once; the last full recheck is partial (9 of 24 turns not run, daily quota) |
| Architecture and functional UI (5) | **5** | Student / session / mode selection, citations, diagnostics, all five states, real backend | — |
| **Level 1 (60)** | **51** | | |
| Level 2 (40) | **30** | 5 verdict classes; misconceptions across turns and sessions; append-only history; recommendations per learner; Level 2 benchmark 6/6; agreement 46/50 verdicts, 49/50 misconception codes | The UI now shows only answer evaluation: misconception status, concept history and next step are built in the backend but not shown since the panel was rebuilt (milestone A only) |
| **Total (100)** | **≈ 81** | | |

## 3. Deliverables

| Deliverable | State |
|---|---|
| Repository with meaningful commits | ✓ 59 commits, pushed to `main` |
| `.env.example` files | ✓ backend, frontend, root |
| README: architecture, source inventory, setup, API, model config, UI guide, decisions, limitations, GCP mapping + cost | ✓ all sections present, in plain language; full reference in `docs/DETAILED_GUIDE.md` |
| Evaluation artefacts | ✓ `backend/evaluation/report.md` + raw results |
| Demo video (≤ 3 min, with a failure path) | ✗ not in the repository; cannot be checked here (`docs/DEMO_SCRIPT.md` is ready) |
| AI usage declaration | Partial: draft; owner items open (AI thread links, YC Paxel report, other tools) |

## 4. Blockers and fixes before deployment

| # | Issue | Effect | Fix |
|---|---|---|---|
| 1 | ~~`frontend/vercel.json` did not exist~~ | Fixed: added with the `/api/*` rewrite (backend host to fill in at deploy time); `tests/test_deploy_config.py` checks it matches the dev proxy | — |
| 2 | Uncommitted Challenge fix (D48, 5 files) and the untracked physics-reasoning audit | A deployment from `main` would not include them | Commit after your test |
| 3 | ~~Requirements traceability stale~~ | Fixed: synchronised to 2026-12-09 | — |
| 4 | ~~`docs/API_DOCUMENTATION.md` empty~~ | Fixed: every endpoint, an example turn and the error codes, checked against the code | — |
| 5 | ~~README said "D1–D39"~~ | Fixed: D1–D48 | — |
| 6 | Level 2 UI shows evaluation only | Level 2 UI marks at risk | Next milestones (misconceptions, states, recommendations) |
| 7 | Free-tier Gemini quota | A public URL spends the daily quota for every visitor; the benchmark recheck needs a quota reset | Paid key, or demo and benchmark on different days |
| 8 | No authentication | Fine for synthetic students only; never real student data | Keep the "synthetic data only" note |
