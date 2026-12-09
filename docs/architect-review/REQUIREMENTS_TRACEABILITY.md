# Requirements Traceability

Status key: VERIFIED · IMPLEMENTED — UNVERIFIED · PARTIAL · MISSING · BLOCKED · NOT APPLICABLE.
Last synchronised: **2026-12-09** against the repository at `90d0b08` plus the uncommitted D48 Challenge change. Source of requirements: `docs/ASSESSMENT_ANALYSIS.md` §2 (from the assessment PDF). The scored estimate and the pre-deployment checks are in [`docs/FINAL_CHECK.md`](../FINAL_CHECK.md).

"VERIFIED" means an automated test and/or a saved live run shows it. Today's checks: backend 400 tests passed (4 live tests skipped, opt-in), ruff clean, migrations at head with no drift; frontend type check, oxlint, prettier and build pass.

## Scoring map

| Criterion | Marks | Status | Evidence |
|---|---:|---|---|
| Multi-turn and context | 20 | VERIFIED (one known gap) | Level 1 benchmark: status 24/24, multi-turn 3/4 (`backend/evaluation/report.md`); `tests/test_conversation.py` |
| Academic retrieval and accuracy | 15 | VERIFIED (one known gap) | 21/21 answered turns cite the expected source, 21/21 valid citations; τ calibration in `docs/RETRIEVAL_EVALUATION.md` |
| Contemporary knowledge and citations | 10 | VERIFIED | CK1 passes; dated ISRO / NASA documents in `docs/SOURCE_INVENTORY.md` |
| Reliability and evaluation | 10 | VERIFIED | 9 cases, RAG vs direct, P50 / P95, real vs mocked separate; failure paths in tests |
| Architecture and functional UI | 5 | VERIFIED | React + TS UI on the real backend; all five states |
| Level 2 (optional) | 40 | PARTIAL | Backend complete and benchmarked (6/6); UI currently shows answer evaluation only |

## Level 1 requirements

| Ref | Requirement | Status | Evidence / gap |
|---|---|---|---|
| — | Local execution (Docker Postgres + pgvector, FastAPI, React) | VERIFIED | README Setup; `/health/ready` ok |
| — | Stack: Python/FastAPI, React + TS, Gemini, Gemini Embedding + pgvector, Google Gen AI SDK | VERIFIED | `gemini-3.5-flash-lite` (fallback `gemini-3.5-flash`), `gemini-embedding-2` 768 d; D29–D31 |
| A | NCERT acquired by the candidate, edition mapped (old chapter names → 2026-27 Ch 4 / Ch 6) | VERIFIED | `scripts/acquire_sources.py`, `docs/SOURCE_INVENTORY.md`; raw PDFs git-ignored |
| A | Traceable metadata, semantic retrieval (not a question bank), real page / section / URL citations | VERIFIED | `knowledge_chunks` + `chunk_embeddings`; hybrid vector + full-text; `ResolvedCitation`; `tests/test_hybrid_retrieval.py`, `test_knowledge_store.py` |
| A | Gap | PARTIAL | First-law passage sometimes missed (benchmark CK2); D48 second chance added, not yet re-benchmarked |
| B | Context over 4–6 exchanges, implicit references, corrections, topic changes | VERIFIED | Query rewrite (D-series), MT1–MT4; demo chain passes 5/5 |
| B | Isolated sessions, new session, documented history handling | VERIFIED | `load_history` (session- and mode-scoped, D46); `docs/DETAILED_GUIDE.md` Conversation API |
| B | Clarify ambiguity; correct false premises | VERIFIED (one gap) | `clarification_needed`, `premise_correction`; a vague first turn can pass τ (MT4 t1) |
| B | Missing evidence vs provider error | VERIFIED | `insufficient_evidence` vs retryable `provider_error`; `tests/test_conversation.py` |
| C | Learn: accurate, age-appropriate, examples | VERIFIED | `mode_learn.md` (D36) |
| C | Challenge: hints, evaluate before revealing | VERIFIED | `mode_challenge.md` (D36, D44, D48); server hint-level check; `tests/test_challenge_hints.py` |
| C | Research: hypotheses, comparisons, safe investigations, evidence vs speculation | VERIFIED | `mode_research.md` (D45); grounding check sections |
| — | Demo scenario: third law → thrust → vacuum → ISRO launch vehicle | VERIFIED | Benchmark MT1 5/5; `scripts/chat_demo.py` |
| D | Contemporary links, dated supplementary documents, marked apart from textbook, curriculum link, refuse unrelated | VERIFIED (partial score) | `contemporary_connection`; CK1 pass, CK2 fail (retrieval gap); NASA pages carry no date |
| E | UI: student / session / mode selection, conversation, sources, diagnostics, five states, real backend, validated structured output, interface documented | VERIFIED | `frontend/`; `tests/test_api_contract.py`; README "Using the app"; `docs/API_DOCUMENTATION.md` |
| F | Bounded requests, timeouts, output validation, injection-safe evidence, no committed secrets, reproducible setup, logging | VERIFIED | Request budget, deadline, schema validation + repair, evidence quoted as data; `tests/test_request_budget.py`, `test_response_validator.py`, `test_gemini_client.py` |

## Evaluation requirements

| Requirement | Status | Evidence / gap |
|---|---|---|
| 9 Level 1 cases (4 multi-turn, 3 retrieval, 2 contemporary), written before running | VERIFIED | `evaluation/fixtures/level1_cases.yaml`, sha256-pinned |
| Ambiguous / unsupported query and session-isolation check | VERIFIED | MT4 t3, MT4 t1; isolation tests |
| Direct LLM vs RAG, same settings; denominators, rules, model IDs, P50 / P95 | VERIFIED | `evaluation/report.md` |
| Real vs mocked runs kept separate; small-n caveat | VERIFIED | Report "Read with care" |
| Latest full recheck | PARTIAL | `level1_eval_20261209T032758Z`: 15 of 24 turns run (daily quota); rerun with `--resume --rerun-failed` |

## Level 2 requirements

| Requirement | Status | Evidence / gap |
|---|---|---|
| 5 verdict classes, no inference of private thought or ability labels | VERIFIED | `evaluate_answer.md` + server checks; agreement 46/50 verdicts (`docs/LEARNING_INTELLIGENCE.md`) |
| Misconceptions across turns and sessions; misconception vs careless wording vs numerical error vs missing evidence | VERIFIED | 8 codes, 49/50 agreement; `tests/test_learning_rules.py` |
| Later answers revise diagnoses without overwriting history | VERIFIED | Append-only tables (`0004_learning_intelligence`) |
| Recommendations differ for ≥ 2 learners and update with new evidence | VERIFIED | Level 2 benchmark 6/6 (`results/level2_cases_20261209T081635Z.json`) |
| UI: evaluation, evidence, misconception status, concept history, next step; updates on a new answer | PARTIAL | `AnswerEvaluationPanel` (milestone A) shows evaluation and evidence for the current session; misconception status, concept history and next step are in the API but not displayed since the rebuild (`LearningIntelligencePanel` kept, not rendered) |
| 6 Level 2 benchmark cases | VERIFIED | 6/6 pass |

## Deliverables

| Deliverable | Status | Evidence / gap |
|---|---|---|
| Repository with meaningful commits | VERIFIED | 59 commits on `main` |
| `.env.example` | VERIFIED | root, `backend/`, `frontend/` |
| README: architecture diagram, source inventory, setup, API, model config, UI guide, decisions, limitations, GCP mapping + costs | VERIFIED | `README.md` (short, plain version; full reference in `docs/DETAILED_GUIDE.md`) |
| Evaluation artefacts | VERIFIED | `backend/evaluation/` |
| Demo video (≤ 3 min, with a failure path) | MISSING (owner) | Not in the repository; script in `docs/DEMO_SCRIPT.md` |
| AI usage declaration | PARTIAL (owner) | `docs/AI_USAGE_DECLARATION.md` draft; thread links, YC Paxel report and other tools to add |
| Cloud deployment (advantage, not required) | IMPLEMENTED — UNVERIFIED | `docs/DETAILED_GUIDE.md` "Deploy to Vercel", `backend/vercel_app.py`, `frontend/vercel.json` (backend URL to fill in); not deployed yet |
