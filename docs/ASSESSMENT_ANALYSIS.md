# Assessment Analysis — B.I.K.I. Context-Aware Academic AI

Status: Milestone 1 · Written 2026-12-07 · Based on direct inspection of all three supplied resources.

## 1. Supplied resources (verified)

| # | File (canonical name) | Inspected | Notes |
|---|---|---|---|
| 1 | `docs/assessment/01_BIKI_AI_ML_Technical_Assessment.pdf` | All 6 pages | Issued by AIRMAN Aeronautics Pvt Ltd for BIKI. |
| 2 | `data/reference/02_Student_Interactions.json` | All 50 records + header | SHA-256 `97239398…69d3`. Never modified. |
| 3 | `docs/assessment/03_Frontend_Reference.png` | Full image, 1600×1100 | The PDF names it `.png`. |

**Not in the repository (2026-12-09):** the assessment PDF and the frontend reference PNG are BIKI's material, so they were removed from the repository before it was published; keep your own copies in `docs/assessment/` (git-ignored). The student dataset stays: the importer and the tests need it.

**Housekeeping performed:** the files arrived as `02_Student_Interactions.json.json` and `03_Frontend_Reference.webp.png`. The second was a PNG with a misleading `.webp` part. Both were renamed to the canonical names the PDF uses, and the SHA-256 hashes were checked before and after (identical).

## 2. What the assessment requires (from the PDF)

### Constraints (p.1)
- 48-hour window. Level 1 is mandatory (scored /60); Level 2 is optional but strongly preferred (+40 → /100).
- **Local execution is mandatory**; cloud deployment is only an advantage.
- Scope: CBSE / NCERT Class 9 Science (Physics), *Motion* and *Force and Laws of Motion*. The candidate must obtain the textbook edition independently and confirm the chapter scope.
- BIKI supplies no processed textbooks, embeddings, concept maps, labelled answers, prompts, API schemas or architecture.
- Stack: Python (required, FastAPI preferred), React + TypeScript (required), at least one real LLM (Gemini preferred), Gemini Embedding with pgvector or Vertex Vector Search, and native Python / ADK / LangGraph with the Google Gen AI SDK. Any deviations must be explained, along with the GCP path.

### Level 1 (pp.2–3)
| Ref | Requirement | Key phrasing |
|---|---|---|
| A | Academic research & retrieval | Acquire NCERT yourself; traceable metadata; **semantic retrieval, not a question bank**; cite actual pages/sections/URLs; don't redistribute restricted material |
| B | Multi-turn (**primary focus, 20/60 marks**) | Context over follow-ups, implicit references, corrections, topic changes; ≥4–6 exchanges; isolated sessions; new sessions + documented history handling; clarify ambiguity; correct false premises; **distinguish missing evidence from provider errors** |
| C | Three modes | Learn = accurate, age-appropriate + examples. Challenge = hints/questions, **evaluate before revealing**. Research = hypotheses/comparisons/safe investigations, **evidence vs speculation** |
| — | Demo scenario | Newton's 3rd law → rocket thrust → propulsion in vacuum → ISRO launch vehicle, with real references |
| D | Contemporary knowledge | Inertia→seat belts, acceleration→EVs, momentum→spacecraft. Live retrieval **or dated supplementary documents**; show publication dates; mark it as distinct from textbook content; explain the curriculum link; refuse or clarify unrelated requests |
| E | Minimal React UI | Student/session selection; mode selection; conversation; source references; diagnostics (model, latency, tokens, evidence IDs/scores); states: loading, empty, error, unsupported, retry. **Must call the real backend.** Structured outputs validated; interface documented in README |
| F | Reliability & local run | Bounded requests, timeouts, output validation; retrieved content treated as untrusted (prompt injection); no committed secrets; reproducible setup; log model ID, latency, retrieval config, tokens, failures, recovery |

### Level 2 (p.4), designed now and built after Level 1
- Answer evaluation into 5 classes: correct / partially correct / incorrect / correct-with-flawed-reasoning / insufficient evidence. No inference of private thought or ability labels.
- Misconceptions across turns *and sessions*; distinguish misconception vs careless wording vs numerical error vs missing evidence; evidence-linked concept estimates; **later answers revise diagnoses without overwriting history**.
- Recommendations that differ for ≥2 learners on the same topic and update with new evidence.
- UI: evaluation, evidence, misconception status, concept history, next step; a new answer updates the displayed state.

### Evaluation (p.5)
- Level 1 benchmark has **9 cases**: 4 multi-turn (4–6 exchanges each), 3 academic retrieval, 2 contemporary knowledge. Level 2 adds 6 more (15 total).
- Inputs and expected outcomes are authored *before* running. Use unseen wording and document the source/rubric for each case. Include ≥1 ambiguous/unsupported query and a session-isolation check.
- Failure paths are demonstrated separately, through automated tests or reproducible checks.
- Direct LLM vs RAG on the same cases with comparable settings. Report denominators, scoring rules, model IDs, config, representative outputs, known failures and P50/P95 latency. Keep **real vs mocked** runs separate. Small-n caveat.

### Deliverables & rubric (p.6)
Repo with meaningful commits, `.env.example`, README (architecture diagram, source inventory with edition/date, setup, API, model config, UI guide, decisions, limitations, GCP mapping + costs), evaluation artefacts, ≤3-min demo video (must include a failure/uncertainty path), AI usage declaration.

| Level 1 area | Marks |
|---|---|
| Multi-turn and context | 20 |
| Academic retrieval and accuracy | 15 |
| Contemporary knowledge / citations | 10 |
| AI reliability and evaluation | 10 |
| Architecture and functional UI | 5 |

**Implication:** effort should go where the marks are. Multi-turn handling and retrieval quality outweigh UI polish 7:1. "Costly models, extra frameworks and visual polish do not earn marks by themselves."

## 3. Student interaction dataset (Resource 2)

### Validated profile (scripted check, 2026-12-07)
| Check | Expected | Actual |
|---|---|---|
| Header `student_count` / `total_interactions` | 5 / 50 | 5 / 50 |
| Distinct students | 5 (STU_001–005) | 5 ✔ |
| Distinct sessions | 10 | 10 ✔ (`STU_00x_S01`, `STU_00x_S02`) |
| Records per session | 5 | 5 for every session ✔ |
| Turn IDs | reset per session | 1–5 in every session ✔ |
| Duplicate `(session_id, turn_id)` | none | none ✔ |
| File already ordered by student → timestamp | — | yes |
| Grade | 9 | 9 for all 50 |
| Confidence values | — | high 31 · medium 14 · low 5 |
| Header flags | — | `version: "1.0"`, `synthetic: true` |

Timestamps are ISO-8601 with a `+05:30` offset. Each session's turns are 3 minutes apart. S01 sessions fall on 2026-11-24 and S02 sessions on 2026-11-25, with each student in a different hour.

### Structural findings that drive design
1. **S01 is always Motion and S02 is always Force and Laws of Motion.** All five students received the **same 10 tutor prompts**, which makes cross-student comparison on identical items possible. This is ideal for Level 2.
2. Each record is a *triplet*: **tutor prompt → student answer → historical tutor follow-up**. The `question` field is the tutor's prompt. The follow-ups are Socratic nudges, not answers or gold labels (the header says so explicitly).
3. **Confidence is unrelated to correctness.** STU_003 reports *high* confidence on all 10 turns while giving answers that contradict NCERT on most items, e.g. "Both are 120 m", "Moving means accelerating", "It cannot accelerate in a vacuum because there is no air to push against", "speed is conserved". STU_001 is high-confidence and well-reasoned. This is the concrete reason confidence must never be used as a correctness signal.
4. The data contains Level 2 signals but no labels. Examples of behaviour patterns (my reading, **not** supplied labels):
   - STU_002 gives correct numbers but says they memorised them ("I copied the formula"). That is correct with missing reasoning.
   - STU_004 starts with errors and self-corrects ("I first got 2.5; now I think … 2 m/s²", "I used to think a push had to continue"). That is a revision trajectory.
   - STU_005 is mostly correct but holds specific misconceptions ("horizontal v–t line means constant non-zero acceleration", "force is needed to sustain motion", "rocket needs air", "momentum is lost").
   - STU_003 shows a consistent naive-impetus pattern across both sessions.

   These readings will become **candidate-authored expected outcomes** for the Level 2 benchmark. They will be documented as such and never stored as if they came from BIKI.
5. Content overlap with the demo scenario: the S02 turn 4 prompt is "Why can a rocket accelerate in a vacuum?", and the S02 turn 3 prompt is the bus-braking/inertia question, which is the same example shown in the UI reference.

### Consequences
- Imported records go into their own relational table (`assessment_interactions`). They are **never embedded** into the academic vector store and **never used as grounding evidence**.
- Rendering order is tutor prompt → student → tutor follow-up, sorted by `(student_id, timestamp, session_id)`.
- The UI label "Session 02" maps to `STU_003_S02`.

## 4. Frontend reference (Resource 3)

| Region | Elements seen in the image | Required behaviour |
|---|---|---|
| Header | "BIKI", "AI Learning Playground", "ASSESSMENT UI / FUNCTIONAL REFERENCE" | Static branding |
| Left: "Level 1 / Conversation" | STUDENT dropdown (STU_003), SESSION dropdown (Session 02), "+ New session" | Driven by `/students` and `/students/{id}/sessions` |
| | "Class 9 · Science (Physics) · Motion / Force" | Scope label |
| | Learn / Challenge / Research segmented control (Learn active) | Mode sent with each message |
| | "Conversation history" with STUDENT bubbles (right, tinted) and BIKI bubbles (left, bordered) containing an explanation **and** a reference line | Grounded answer + citations rendered per message |
| | Input "Enter a question, follow-up or answer…" + Send | The placeholder includes "answer": Challenge mode and Level 2 expect the student to submit answers |
| | Footer note: "Required states: loading · empty · error · unsupported · retry" | All five states implemented |
| Right top: "AI diagnostics" | MODEL "[Actual model ID]", LATENCY "— ms", INPUT TOKENS "—", OUTPUT TOKENS "—" | The "—" placeholders show the expected *unavailable* state |
| | "Retrieved evidence & references": Academic [document/chapter/page], Supplementary [credible source/URL], Retrieved [chunk ID/score/evidence]; "Show actual metadata; no fabricated values" | Separate academic and supplementary groups |
| Right bottom: "Level 2 / Learning intelligence · OPTIONAL EXTENSION" | Student answer evaluation; Misconception & evidence; Understanding/progress; Recommended next activity | Level 1: explicit "not enabled" state, no placeholder scores |
| Footer | "REFERENCE ONLY · React + TypeScript required · Visual polish is not assessed · No hard-coded AI outputs" | — |

The example conversation in the reference (bus braking → seat belt) is an inertia-to-contemporary-application follow-up. It is a good secondary demo script.

## 5. External facts verified during analysis (not from memory)

| Fact | Source | Verified on |
|---|---|---|
| The current NCERT Class 9 Science textbook (2026-27) has **Ch 4 "Describing Motion Around Us"** (displacement, average velocity/acceleration, graphs, uniform circular motion) and **Ch 6 "How Forces Affect Motion"** (force, Newton's three laws). These are the successors of the older "Motion" and "Force and Laws of Motion" chapters. | Text extracted with PyMuPDF from PDFs downloaded from `ncert.nic.in/textbook/pdf/` (InDesign PDFs, modified 2026-05-13). Third-party sites name the book *Exploration*; the exact book title and imprint page are **still to be confirmed** in Milestone 4. | 2026-12-07 |
| The new book also has Ch 7 "Work, Energy, and Simple Machines" and Ch 8 "Journey Inside the Atom". These are **out of scope**. | Same PDFs | 2026-12-07 |
| `gemini-2.5-flash` and `gemini-2.5-pro` are deprecated, with earliest shutdown 2026-12-01 (already past). | Gemini API docs (ai.google.dev now redirects to aistudio.google.com/docs/deprecations) | 2026-12-07 |
| Stable Flash-tier IDs listed: `gemini-3.8-flash`, `gemini-3.6-flash`. Flash-Lite: `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`. Gemini 4 models are listed without a confirmed Stable badge. | aistudio.google.com/docs/models | 2026-12-07 |
| `gemini-3.6+` and Gemini 4 ignore `temperature`/`top_p`/`top_k`, and setting them may become a 400 error. | Gemini text-generation docs | 2026-12-07 |
| Embeddings: `gemini-embedding-2` is recommended. Default 3072 dims, adjustable via `output_dimensionality` (768/1536/3072 recommended); max input 8192 tokens; **does not accept `task_type`** (uses text prefixes such as `task: search result \| query: …` and `title: … \| text: …`). `gemini-embedding-001` is still available with task types. | aistudio.google.com/docs/embeddings | 2026-12-07 |
| Structured output uses `response_mime_type="application/json"` + `response_json_schema`. | Gemini structured-output docs | 2026-12-07 |

**Final model ID verification** will be done against the live `models.list` endpoint using the evaluator's API key (Milestone 5). The doc pages are a guide, not proof of account access.

## 6. Discrepancies, risks and decisions

| # | Issue | Decision / mitigation |
|---|---|---|
| D1 | The PDF names chapters "Motion" and "Force and Laws of Motion"; NCERT's current 2026-27 book renames and renumbers them (Ch 4, Ch 6). | Use the **current official edition** as the primary source, and map the assessment's topic names to the new chapters explicitly in the source inventory and in chunk metadata (`curriculum_topic`). If the previous edition is still officially available, consider adding it as a secondary source. Document this either way. |
| D2 | NCERT textbooks are copyrighted. | Download at setup time into `data/raw/` (gitignored). Commit only the URLs, hashes, metadata and the ingestion script. |
| D3 | Model churn: 2.5-series models are already retired. | Model IDs come only from env vars. A startup check calls `models.get`, and `/health` reports the configured model. |
| D4 | No `GEMINI_API_KEY` in the environment. | **Blocker for Milestones 4–5 and 8.** Required from the user. |
| D5 | Docker daemon not running. | **Blocker for Milestone 2 DB work.** Docker Desktop must be started. |
| D6 | Imported historical sessions contain unverified tutor turns. | Imported sessions are **read-only**. Live conversation happens in live sessions; historical turns are never injected into LLM prompts as truth. |
| D7 | Temperature cannot be pinned on current models. | "Comparable settings" for Direct vs RAG means same model, same defaults and same output cap. Variance is disclosed. |
| D8 | Local Python is 3.14 (very new; some wheels may lag). | **Revised in M2:** every dependency installed on 3.14.4 from native `cp314` wheels (none built from source), so the backend pins Python 3.14 via `backend/.python-version`; uv fetches it on other machines. Re-check when M4 adds PyMuPDF/lxml/google-genai. |
| D9 | Empty placeholder files exist (`docs/architect-review/*`, `README.md`, `docker-compose.yml`, `.gitignore`, `backend/.env.example`, `docs/API_DOCUMENTATION.md`, `docs/SOURCE_INVENTORY.md`). | They will be filled in during the milestones that own them. `docs/architect-review/` is not in the brief, so it is left untouched. |
