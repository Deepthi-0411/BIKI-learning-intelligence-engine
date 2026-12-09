# Physics reasoning enhancement: repository audit and implementation plan

**Stage 1 of the "CBSE Class 9 Physics Reasoning Enhancement and Gemini Fine-Tuning" request (2026-12-09).**
This document is the audit and the proposed plan only. No production code was changed for it. Nothing below is approved yet; section 6 lists the decisions the owner has to make before stage 2 starts.

---

## 1. Repository audit (what exists today, read from the code)

### 1.1 Gemini integration

| Item | Value | Where |
|---|---|---|
| SDK | Google Gen AI SDK (`google-genai`), `genai.Client(api_key=...)`: the **Gemini Developer API** (AI Studio key), not Vertex AI | `app/services/gemini_provider.py` (`build_sdk_client`) |
| Primary generation model | `gemini-3.5-flash-lite` | `app/core/config.py` `gemini_model` |
| Fallback model | `gemini-3.5-flash` (own quota; used on 503 / rate limit / breaker open) | `gemini_fallback_model` |
| Routing | `GenerationRouter`: one `GeminiClient` per model, per-model circuit breaker, client-side RPM pacing (10/min), request budget per turn (4) | `app/services/generation_router.py`, `rate_limiter.py`, `deadline.py` |
| Output | Structured JSON (`response_json_schema` = `LLM_OUTPUT_JSON_SCHEMA`), one format repair on invalid output, then the other model | `tutor_service.py`, `response_validator.py`, `prompts/format_repair.md` |
| Thinking | `low` for answers, `minimal` for helper calls (rewrite, concept query) | `gemini_thinking_level`, `gemini_helper_thinking_level` |
| Max output | 2048 tokens (thinking included) | `gemini_max_output_tokens` |
| Model check at startup | `GET /health/models` confirms both IDs against `models.list` for the key | `app/services/model_check.py` |
| Embeddings | `gemini-embedding-2`, 768 dims, 236 chunk embeddings stored in pgvector | `gemini_embedding_model`, `chunk_embeddings` |

Model IDs live only in configuration (`GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL` in `backend/.env`, documented in `.env.example`); no key is in source code.

### 1.2 Generation pipeline (one student turn)

`POST /sessions/{id}/messages` → `ConversationService.post_message`:
1. Store the student message (idempotent by `client_message_id`).
2. **History**: `load_history(..., mode=)`: the last 8 completed messages of this session **in the same mode** (D46); older tutor turns shortened to 300 chars.
3. **Query rewrite** (`query_rewriter`, helper call) when the message depends on history.
4. **Hybrid retrieval** (`retriever` + `tutor_service._select`): cosine (pgvector) + full-text, fused by reciprocal rank, gated at τ = 0.65 cosine, top-k 5. **Concept query** (`query_expander`, helper call) when the student's own words retrieve weakly (best < 0.68, < 2 kept, or no strong NCERT match), and since D48 also once after a refusal that had evidence.
5. **Prompt** (`prompt_builder.build_prompt`): `base_system.md` + `mode_<mode>.md`; evidence blocks E1..En (section passages before the chapter summary, D42); history as `<turn>` blocks.
6. **Generate** (router, JSON schema) → validate → citations resolved to evidence (`citation_validator`) → **grounding check** (`grounding_check.py`: warnings only, e.g. uncited number, formula not in cited evidence, mode shape) → Challenge checks (honest hint count, closed without a correct attempt).
7. Store the reply with full diagnostics (model, attempts, tokens, latency, retrieval, warnings).

### 1.3 Prompts and mode instructions (`backend/app/prompts/`)

| File | Role |
|---|---|
| `base_system.md` | Identity (Class 9, *Exploration* 2026, **Chapters 4 and 6 only**), grounding and citation rules, applying a cited law to a new situation, formula rule, refusal statuses, false premises, history, injection safety, safety |
| `mode_learn.md` | Short direct answer + one example |
| `mode_challenge.md` | Hint-based tutoring: never give the answer away (D44), student's own questions as small steps, part-by-part verdicts, configurable hint limit (D48) |
| `mode_research.md` | Answer → textbook link → inference → open question (D45) |
| `query_rewrite.md`, `query_expand.md` | Helper calls for retrieval |
| `evaluate_answer.md` | Level 2 answer evaluator |
| `format_repair.md` | JSON repair |

### 1.4 Knowledge base (live database)

| Source | Chunks |
|---|---|
| NCERT *Exploration* Grade 9, **Ch 4 Describing Motion Around Us** (4.1 straight-line motion … 4.3 kinematic equations, 4.4 circular motion, graphs) | 41 |
| NCERT *Exploration* Grade 9, **Ch 6 How Forces Affect Motion** (6.1 force … 6.7 systems of objects; inertia in 6.3–6.4; momentum mentioned once, 6.5) | 43 |
| NASA Glenn (Newton's laws, thrust, rockets) | 17 |
| ISRO (PSLV, GSLV, LVM3, Chandrayaan-3, CE-20) | 17 |

Text search of the stored NCERT chunks: **no** passages on free fall, Archimedes' principle, work done, kinetic energy or sound; "gravity"/"weight"/"buoyant" appear only as examples of forces in Ch 6.

### 1.5 Evaluation and tests

- `backend/evaluation/run_eval.py` + `scoring.py`: Level 1 benchmark, 9 fixed cases / 24 turns, variants `rag`, `rag_no_rewrite`, `direct` (no retrieval), automatic scoring (status, required / forbidden content, retrieval hit, citation hit, validity), fixture hash pinned, `--resume`. Report: `evaluation/report.md`.
- `run_level2_eval.py` + `level2_cases.yaml`: Level 2 answer evaluation (50 dataset answers, 6 cases).
- `scripts/answer_quality_check.py`, `validate_retrieval.py` (τ calibration), `chat_demo.py`.
- `backend/tests/`: 400 mocked tests (MockGemini fakes, Postgres test DB), live provider tests opt-in (`RUN_LIVE_PROVIDERS=1`). Frontend: oxlint, tsc, Vite build.

### 1.6 Environment

`backend/.env` (never committed, never overwritten) holds `GEMINI_API_KEY` and the Postgres settings; every other setting has a documented default in `.env.example`. Quota reality from earlier runs: the free-tier key is paced at 10 requests/min and the daily quota ran out once during the 50-answer Level 2 run.

---

## 2. Findings that shape the plan

1. **The syllabus in the request does not match the current textbook.** The 2026-27 NCERT *Exploration* Grade 9 book (the one BIKI is built on) has these physics chapters: **4 Describing Motion Around Us, 6 How Forces Affect Motion, 7 Work, Energy and Simple Machines, 10 Sound Waves: Characteristics and Applications**. Gravitation is, per a third-party summary, *no longer a standalone chapter* (partly folded into Ch 6); buoyancy and Archimedes' principle are not mentioned. This must be confirmed against the official NCERT PDFs before any Gravitation question is labelled "in syllabus". The request's topic list (with Gravitation, buoyancy) follows the older book.
2. **BIKI can only cite what it has ingested: Ch 4 and Ch 6.** Questions on work, energy or sound would retrieve nothing and be refused, by design. Covering Ch 7 and Ch 10 means ingesting those two chapters (an *additive* step: chunk and embed only the new chapters, about 80 chunks; the existing 236 embeddings stay untouched).
3. **Request §8 conflicts with an owner decision.** §8 asks Challenge mode to "solve step by step" and explain the answer. D44 (owner, 2026-12-09): *"answer dumping should not be done"*; Challenge never gives the answer away, only hints, and explains after a correct attempt. Proposed resolution in §4.4: the 9 reasoning steps become BIKI's internal, verified solution that drives the hints and checks the student's attempt; the student sees the steps only as hints, and the full worked solution only after they get it right (plus the harder follow-up).
4. **"Do not refuse because the exact question is not in NCERT"** is already the rule when the governing law is retrieved (`base_system.md`, "Applying the evidence"; D48 second chance). What BIKI must not do is answer **from memory** a concept it has no source for; that is the grounding guarantee the project is built on. So the fix for unfamiliar problems is better retrieval + a verified solver, not dropping grounding.
5. **Fine-tuning is possible for BIKI's exact models, but not with the current key or SDK setup.** Google's supervised fine-tuning page lists *Gemini 3.5 Flash-Lite* and *Gemini 3.5 Flash* among tunable models ([About supervised fine-tuning](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning)). Tuning runs on **Vertex AI only** (Google Cloud project with billing, Vertex AI API, a Cloud Storage bucket for the JSONL, the tuning service agent). For Gemini 3.x, tuning runs on the `us` / `eu` multi-region endpoints and tuned models are served there or on `global`; another doc version and the release notes describe 3.5 Flash tuning as **Preview** (June 2026), so availability must be re-checked on the day. The tuned model is called at a Vertex **endpoint** (`projects/…/locations/…/endpoints/…`), not by a model ID on the Developer API, so BIKI needs a second client type (Vertex auth via service account / ADC) behind the existing router. Google recommends starting with ~100 examples and default hyperparameters, and `MINIMAL` thinking for tuned Gemini 3 models (BIKI uses `low` today).
6. **Expect modest gains from 100–250 examples.** Small SFT sets mostly teach format and style (the tutoring pattern, the verification habit). Reasoning gains on unseen problem families are uncertain, so the plan measures **B (better prompts + RAG + verifier)** before deciding whether **C (tuned)** is worth the cost and the extra infrastructure. The comparison metric is correctness and transfer, not length.
7. **Quota is the practical limit for evaluation.** A 100-question benchmark × 3 variants is ≥ 300 generations plus retrieval helpers; at 10 RPM and the free daily quota, a full run needs a paid key or several days.

---

## 3. Proposed architecture (additive, nothing removed)

```
Student question
 → mode (unchanged)
 → RAG retrieval (unchanged; + Ch 7 / Ch 10 if approved)
 → generation: baseline Gemini (Developer API)  ──or──  tuned Gemini (Vertex endpoint)
      selected by config, per mode; baseline stays the fallback
 → solution verification (new): units, numbers and formulas checked by deterministic code
 → educational response (unchanged contract: answer, citations, hint state, diagnostics)
```

New code lives in a separate package, `backend/reasoning/`, with its own tests; the app imports only the verifier (stage 4) and the model switch (stage 6).

| Module | Purpose |
|---|---|
| `reasoning/schema.py` | Pydantic schema of one training / benchmark item (§4.1) |
| `reasoning/solvers.py` | Deterministic solvers per problem family (kinematics, F = ma, momentum, work / energy / power, v = fλ, echo), SI units with dimension checks |
| `reasoning/families/*.yaml` | Problem families: parameter ranges, formula ids, misconceptions, wording variants |
| `reasoning/generate.py` | Candidate generation: deterministic values and answers from the solvers; optional Gemini paraphrase of the wording, marked *unverified* until reviewed |
| `reasoning/validate.py` | Schema, recomputed answers, units, syllabus tags, near-duplicate detection (token shingles + Jaccard, no embedding cost), split leakage check |
| `reasoning/review.py` | Human review queue: status `candidate → reviewed → approved / rejected`, reviewer, note; only `approved` is exported |
| `reasoning/export_jsonl.py` | Vertex SFT JSONL (`systemInstruction` + `contents` user/model), train / validation files; the production system prompt is used as `systemInstruction` so training matches serving |
| `reasoning/eval/` | Held-out benchmark runner + scoring (§4.3), variants A / B / C |

## 4. Design details

### 4.1 Dataset item schema (draft)

`id` (family-scoped, e.g. `KIN-ACC-03-v2`), `family_id`, `chapter` (NCERT 2026 chapter no. and title), `concepts` (tags from the existing `learning/concepts.yaml` taxonomy, extended), `level` (1–4), `learning_objective`, `item_type` (standard / unfamiliar variation / multi-step / real-world / irrelevant data / missing data / incorrect student solution / multi-turn), `question`, `given` (symbol, value, unit), `unknown`, `formulas` (ids + why each applies), `solution_steps`, `final_answer` (value, unit, tolerance), `explanation`, `misconception` (code + student-style wrong answer), `follow_up` (harder question), `verification` (`solver` | `human` | `unverified`, solver output, reviewer), `source` (`generated`; NCERT section **only** when a stored chunk states the formula, never invented).

### 4.2 Splits

Split **by family**, not by item: every variant of one family lands in the same split. Proposed: 70 % train, 15 % validation, held-out benchmark families never used for training or prompt tuning. A test fails if any benchmark question is a near-duplicate of a training question (same check the Level 1 fixture already has).

### 4.3 Benchmark and scoring

≥ 100 held-out questions over the approved chapters and all four levels (Levels 3–4 weighted for Challenge). Automatic where it can be:
- final answer: numeric within tolerance + correct unit (solver ground truth);
- formula selection: expected formula id appears in the structured solution;
- calculation and unit correctness: the verifier re-runs every stated computation;
- curriculum alignment: cited chunk is from the expected chapter / section;
- uncertainty handling: items with missing data must ask for it; out-of-syllabus probes must say so.

Judged (by a rubric, a second model as judge **and** a human-reviewed sample, since a Gemini judge grading Gemini is biased): reasoning validity, readability, misconception detection, transfer. Reported per variant A / B / C with the same retrieval and instructions, and with length controlled (a longer answer does not score higher).

Two run modes, because Challenge must not reveal answers: **solver mode** (the model is asked for the full solution; measures reasoning) and **tutor mode** (the production Challenge prompt; measures that hints are correct, do not leak the answer, and that the attempt verdict is right).

### 4.4 Challenge mode (respecting D44)

The model's structured output gains a hidden `solution` object (what is asked, knowns / unknowns, concept, formula and why, steps, result with unit). The server verifies it with `reasoning/solvers.py` before the reply is shown. The student sees, in order: a guiding question → hints built from the next unrevealed step → a verdict on each attempt checked against the verified result → after a correct final answer, the worked solution and its physical meaning → one harder related question. A solution that fails verification is never shown as correct (warning + the model is asked once to fix it; otherwise BIKI says it cannot check this one).

### 4.5 Model switch

New settings (defaults keep today's behaviour exactly): `GENERATION_BACKEND_TUNED=` (empty = off), `GEMINI_TUNED_ENDPOINT=projects/…/endpoints/…`, `GEMINI_TUNED_MODES=challenge`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, credentials through Application Default Credentials (no key in code). A `VertexGeminiClient` implements the same `GenerationProvider` protocol, so `GenerationRouter` routes Challenge turns to the tuned endpoint first and falls back to the baseline models on any failure. Diagnostics record which model answered.

---

## 5. Milestones (each ends with tests, a short report and owner approval before the next)

| # | Milestone | Deliverables | Cost / approval |
|---|---|---|---|
| 1 | **Audit and plan** (this document) | Repository audit, findings, plan | Done; needs the decisions in §6 |
| 2 | Curriculum matrix, schema, solvers, validators | Coverage matrix (chapter → section → concept → stored chunk), `schema.py`, `solvers.py`, `validate.py`, `review.py`, tests | No API cost |
| 3 | Seed dataset (100–150 items) | Families + generated items with solver-verified answers, review queue; owner/teacher reviews a sample | Optional Gemini paraphrases (small) |
| 4 | Held-out benchmark (≥ 100) and baseline | Benchmark file, runner, scoring; **A** (current) and **B** (improved Challenge + verifier) measured | ≈ 300–600 Gemini calls: paid key or several days of free quota |
| 5 | Tuning preparation | JSONL exporter + validator, train / validation files, tuning config, step-by-step Vertex instructions | No cost; **no job submitted** |
| 6 | Tuning and integration (only if approved) | Vertex tuning job, **C** measured with the same benchmark, `VertexGeminiClient` + config switch, fallback tests | Paid (Vertex tuning + endpoint); needs a GCP project, billing, bucket; owner approval |
| 7 | Final technical report | Measured A / B / C, limitations, recommendation | — |

Optional, between 2 and 3, if approved: ingest NCERT Ch 7 and Ch 10 (additive, ~80 new chunks embedded; existing embeddings untouched; τ re-checked with `validate_retrieval`).

## 6. Decisions needed from the owner

1. **Chapters.** (a) Ch 4 + Ch 6 only (what BIKI has today), (b) also ingest Ch 7 Work and Energy and Ch 10 Sound from the official NCERT 2026-27 PDFs (additive), or (c) also Gravitation, which appears not to be in the 2026-27 book (would need the official book checked; otherwise only as out-of-syllabus probes).
2. **Challenge behaviour.** Keep D44 (hints only; full worked solution after the correct answer), as proposed in §4.4, or change it so Challenge solves unfamiliar problems step by step as §8 of the request describes.
3. **Fine-tuning infrastructure.** Whether a Google Cloud project with billing can be used later (milestone 6). Until then, milestones 2–5 need no Google Cloud account.
4. **Evaluation quota.** Whether a paid Gemini key can be used for milestone 4, or the benchmark runs over several days on the free quota.

## 7. Sources

- Google Cloud, *About supervised fine-tuning for Gemini models*: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning
- Google Cloud, *Tune Gemini models with supervised fine-tuning*: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-use-supervised-tuning
- Google Cloud, *Prepare supervised fine-tuning data for Gemini models*: https://docs.cloud.google.com/gemini/platform/models/tuning/supervised-tuning/prepare-data
- Google Cloud, *Vertex AI release notes*: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/release-notes
- Competishun (third party, not NCERT), *New NCERT Class 9 Science Book 2026-27 "Exploration"*: https://competishun.com/new-ncert-class-9-science-book-2026-27-exploration-all-chapters-what-changed-from-old-book-and-complete-download/
