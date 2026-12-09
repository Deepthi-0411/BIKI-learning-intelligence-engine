# Level 2: Adaptive Learning Intelligence

BIKI judges each student answer against the question and the textbook. It tracks misconceptions across turns and sessions, keeps an evidence-based learning state for each concept, and recommends the next activity. Every conclusion links back to the answers it came from.

The model gives **one judgement per answer**, and server rules check it. Everything after that judgement (misconception status, concept state, recommendation) comes from **documented, deterministic rules**, not from the model. No score is invented.

| Part of the brief | Where it lives |
|---|---|
| A. Answer evaluation | `backend/app/learning/evaluator.py`, prompt `backend/app/prompts/evaluate_answer.md` |
| B. Misconceptions over time | `backend/app/learning/tracker.py` (`_update_codes`) |
| C. Concept learning state | `tracker.py` (`_concept_state`) |
| D. Recommendations | `tracker.py` (`_recommend`) |
| Concepts and misconception codes | `backend/app/learning/concepts.yaml` (version 1) |
| Persistence and API | `backend/app/learning/service.py`, `backend/app/api/learning.py`, migration `0004_learning_intelligence` |
| UI | `frontend/src/components/LearningIntelligencePanel.tsx`, `LearningReportDialog.tsx`, `hooks/useLearning.ts` |
| Dataset processing | `backend/scripts/process_learning_history.py` |
| Benchmark and agreement | `backend/evaluation/level2_cases.yaml`, `backend/evaluation/run_level2_eval.py` |

## Concepts and misconception codes

`concepts.yaml` is a small taxonomy that I wrote. It has 8 concepts, each mapped to its NCERT Class 9 section: distance/displacement 4.1.2, speed/velocity 4.1.3, acceleration 4.1.4, v–t graphs 4.2.3, first law and inertia 6.2/6.4, second law 6.5, third law 6.6, and momentum conservation 6.5/6.7. Each concept lists its key ideas.

There are also 8 misconception codes, each with a description and its linked concepts. For example, `MC_MOTION_NEEDS_FORCE` is "an object keeps moving only while a force acts on it", and `MC_ROCKET_NEEDS_AIR` is "a rocket pushes against the air".

The 10 question texts from the dataset are mapped to their concepts, and the numerical ones have expected values that I worked out (bike 120 m / 0 m; scooter 2 m/s²; constant velocity 0; cart 4 m/s²; collision 2 m/s). A question that is not in the dataset, such as a live Challenge question, gets its concept from the model. The model must pick it from the enum.

The evaluator version is `v1-t<taxonomy version>-<sha256(prompt + taxonomy)[:10]>`. Changing the prompt or the taxonomy changes the version, so old evaluations are never silently mixed with new ones.

## A. Answer evaluation

For each answer (imported or live):

1. **Inputs:** the tutor's question, the student's answer, earlier turns of the same session (shortened), the concept and its key ideas, the server's numeric check, and up to 4 textbook passages. Retrieval uses two queries: the question, and the concept with its key ideas. It goes through the same embeddings and τ gate as the tutor.
2. **One Gemini call** with a strict JSON schema (`GenerationRouter.generate_json`, same retries, fallback model, rate limiting and per-request budget as Level 1). It returns:
   - a verdict, one of `correct`, `partially_correct`, `incorrect`, `correct_flawed_reasoning`, `insufficient_evidence`;
   - the reasoning (`sound` / `flawed` / `absent`);
   - correct and incorrect points, each with an **exact quote** from the answer, and an error type for each incorrect point (`misconception`, `numerical_error`, `careless_wording`, `missing_explanation`);
   - missing ideas, a misconception code, uncertainty with its reason, a follow-up question, feedback, and the passage ids used.
   
   Self-reported confidence is **not sent** to the model.
3. **Server checks** (`check_output`, unit-tested):
   - **Quotes:** a quote that is not in the answer is dropped, with a warning.
   - **Evidence ids:** an evidence id that was not sent is dropped.
   - **Unsupported negative verdicts:** `incorrect` with no quoted error becomes `insufficient_evidence`; `correct_flawed_reasoning` with no quote becomes `correct`.
   - **Contradictions:** `correct` with a serious quoted error becomes `partially_correct`. Careless wording does not count as serious, and neither does an arithmetic slip that the student corrected (the numeric check matches).
   - **Numeric check:** a `correct` answer whose numbers miss the expected value becomes `partially_correct`.
   - **Misconception codes:** a code with no quoted misconception is dropped.
   - **Follow-up:** one is added when the answer is unclear or unexplained.

   Each change is recorded in `warnings`.
4. **Failures:**
   - A provider failure stores nothing and returns 503 `evaluation_<kind>`. The tutor's reply is unaffected.
   - If retrieval fails, the judgement goes ahead without passages and records a warning.

**Uncertainty:** `insufficient_evidence` is a verdict in its own right, with a follow-up question that would settle it. The UI shows the uncertainty and its reason.

## B. Misconceptions across turns and sessions

All of a student's evaluations are replayed in time order (imported `timestamp`, then live messages). For each code:

| From | Event | To | Rule text stored |
|---|---|---|---|
| none / resolved | an answer shows the code | **suspected** | "First answer showing this idea" / "Seen again after it had been resolved" |
| suspected | shown in a second, separate answer | **confirmed** | "Shown in 2 separate answers (S01 t5, S02 t1)" |
| confirmed | 1 explained correct answer on a linked concept | **needs_more_evidence** | "a confirmed idea needs two to count as resolved" |
| suspected | 1 explained correct answer on a linked concept | **resolved** | "Contradicted by explained correct answers (…)" |
| confirmed / needs_more_evidence | 2 explained correct answers | **resolved** | same |
| suspected | an unclear or unexplained answer on a linked concept | **needs_more_evidence** | "neither shows nor contradicts it" |

"Explained correct" means verdict `correct` **and** reasoning `sound`. A right number with no reason does not count as counter-evidence.

The rows are **append-only** (`misconception_events`): each status change is a new row with its rule, supporting evaluations and counter-evidence. A later answer revises the diagnosis without deleting the earlier one, and the UI shows the full trail and a "diagnosis changed" flag.

## C. Concept learning state (no scores)

The state for each concept is recomputed after every answer on it, in this order:

1. The latest answer is `insufficient_evidence` → the state is **unchanged**.
2. The latest answer is `incorrect`:
   - **developing** if its misconception has since been resolved;
   - otherwise **emerging**.
3. A confirmed misconception is still open → **emerging**.
4. At least 2 explained correct answers, the latest answer is one of them, and no misconception is open → **secure**.
5. 1 explained correct answer and no misconception open → **developing** ("one more is needed for secure").
6. Anything else (correct but unexplained, partially correct, flawed reasoning, an open suspected misconception) → **developing**, with the reason.

**no_evidence** means the concept has no evaluated answer yet. Each change is a new `learning_state_snapshots` row with the rule, the evidence evaluations and the counts, so the UI shows a history, not just the current label. Confidence is never used.

## D. Recommendations

There is one recommendation per topic, recomputed after every answer. The first matching rule wins:

| Rule | Condition (within the topic) | Activity |
|---|---|---|
| R1 | a **confirmed** misconception | `revisit_concept`, with links to the NCERT section and page from the database |
| R2 | a suspected / undecided misconception | `clarifying_question` |
| R3 | numerical slips on a concept with no misconception | `numerical_problem` |
| R4 | the latest answer on a concept is incorrect | `simpler_question` |
| R5 | the latest answer is too unclear to judge | `clarifying_question` |
| R6 | right results without a reason (or with a flawed one) | `conceptual_question` ("why") |
| R7 | partially correct | `simpler_question` |
| R8 | everything right and explained | `challenge_question` on the least-evidenced concept |

Each recommendation stores:
- its rule and its rationale, which names the turns;
- the evidence evaluations;
- the earlier recommendations it replaced;
- a `task_prompt`: the UI's **Start this activity** button opens a new Challenge conversation with it, so the student can act on the recommendation at once.

Confidence only changes the wording, for example "stated with high confidence, so it is worth addressing first". It never changes which activity is chosen, and benchmark case R1 checks this.

**Two students, same topic.** Both are on *Force and Laws of Motion*. With the expected outcomes, STU_003 gets `revisit_concept` (the "motion needs a force" idea is confirmed by S01 t5, S02 t1 and S02 t3), STU_004 gets `challenge_question`, and STU_005 gets `clarifying_question`. The test is `test_same_topic_different_justified_recommendations`. The live model gave STU_004 `challenge_question` too.

## Dataset integration

- **Raw data preserved:** `assessment_interactions` is not modified. Evaluations reference it by `(session_id, turn_id)` with a foreign key.
- **No invented ground truth:** the dataset has no labels. `backend/evaluation/fixtures/level2_dataset_expected.yaml` holds **my own** expected outcome for each of the 50 answers, written before running the evaluator and labelled as such. It is used:
  1. as the scripted model output in offline tests;
  2. for a live **agreement** check, which is never called accuracy.
- **Chronological processing:** `uv run python -m scripts.process_learning_history` evaluates each student's answers in time order. Each answer sees the earlier turns of its own session. The script is idempotent (one evaluation per answer and evaluator version), resumes after an interruption, and stops cleanly on a daily-quota error (exit code 3). `--rebuild-only` re-derives the history with no model calls.

## Persistence

Migration `0004_learning_intelligence` adds five tables. It is additive and has a downgrade; `tests/test_migrations.py` runs it as a round trip.

| Table | Contents |
|---|---|
| `concepts` | The taxonomy, synced from `concepts.yaml` |
| `answer_evaluations` | One row per answer and evaluator version. Source `imported` (turn reference) or `live` (message reference); verdict, reasoning, error type, code, uncertainty; JSONB result, evidence, numeric check, diagnostics (model, tokens, latency, warnings) |
| `misconception_events` | Status changes with rule, supporting and counter evaluations |
| `learning_state_snapshots` | State changes per concept with rule, evidence and counts |
| `recommendations` | The recommendation per topic after each answer, with rule, rationale, task prompt and evidence |

Derived rows get deterministic ids, `uuid5(evaluation, code / concept / topic)`, and are inserted with `ON CONFLICT DO NOTHING`. Reprocessing adds nothing (tested). The history is never rewritten.

## API

| Method | Path | Notes |
|---|---|---|
| GET | `/students/{student_id}/learning-state` | Evaluations, concept states with history, misconceptions with history, recommendations per topic, counts of unevaluated imported answers. No key needed |
| GET | `/students/{student_id}/learning-report` | The Learning Intelligence Report: progression per session, changes, answer patterns, concept states, open and resolved misconceptions, recommendations, limitations. Every statement carries the turns behind it |
| POST | `/sessions/{session_id}/messages/{message_id}/evaluation` | Body `{"student_id"}`. Evaluates a live student message as the answer to the tutor message before it. Idempotent (`created: false` on a repeat). Errors: 403 (another student's session), 422 `not_a_student_answer` / `not_an_attempt` (a hint or answer request) / `no_question`, 503 `evaluation_<kind>` (nothing stored) |

The TypeScript types in `frontend/src/types/api.ts` are checked field by field against the OpenAPI schemas (`tests/test_api_contract.py`).

## Frontend

The owner asked (2026-12-09) for Level 2 to be shown milestone by milestone, starting with **A, student answer evaluation**. The app therefore shows the **Student answer evaluation** panel (`AnswerEvaluationPanel.tsx`) next to the AI diagnostics, for the session open in the conversation only: verdict filter with counts, then that session's evaluated answers newest first (a live answer is labelled with its local time). **Refresh** evaluates the session's Challenge attempts that have no evaluation yet (`lib/challengeAttempts.ts`: a student message in the Challenge chat after a reply waiting for an attempt, not a help request), oldest first, then reads the state again; the time of the last update is shown under the button. An opened answer shows the question, the student's words, the verdict in one sentence and whether a reason was given, the evidence from the answer (✓ / ✗ exact quotes, missing ideas), the academic source (NCERT section and page, linked; no chunk ids), an explicit *Not certain* note for `insufficient_evidence` or medium / high uncertainty, and the follow-up question. A collapsed *How answers are evaluated* note gives the method and its limitations. Loading, empty and error states are kept.

The full panel described below (`LearningIntelligencePanel.tsx`, unchanged and not deleted) returns in the next milestone. It has four sections:

- **Recommended next activity:** the activity, its target concept, the rationale, evidence turn chips, NCERT links (for revisit), the **Start this activity** button, and the earlier recommendations.
- **Answer checks:** a compact list, newest first, like the retrieved-evidence list in the diagnostics. Each row shows the turn, the concept, the verdict and the student's answer. Opening a row shows what was right (quoted), what to work on, the next question to ask, and a one-line source (for example "NCERT 6.5, p. 103"). The full judgement (reasoning, error types, uncertainty, evidence ids, model) stays in the API and the report.
- **Misconception analysis:** status, description, supporting answers (quoted), counter-evidence, and the status history with the rule for each change.
- **Concept learning history:** the state for each concept with its NCERT section, the current rule, and the trail of changes (each turn clickable).

**Live update:** in Challenge mode, when BIKI replies to the student's attempt at its question, the frontend posts that message for evaluation. The panel then shows "Evaluating your answer…" and replaces its state with the one returned, with no page reload. A failure shows a notice and leaves the chat unaffected.

**Report:** the Report button opens the Learning Intelligence Report in a dialog.

## Testing

Offline tests (no provider; a scripted model returns my expected outcomes) cover the 14 scenarios in the brief:

- **Evaluation (`tests/test_learning_rules.py`):**
  - correct with sound reasoning;
  - correct result, wrong reason;
  - partially correct;
  - an incorrect answer with a misconception;
  - a numerical slip that the student corrected;
  - insufficient evidence;
  - quotes not found in the answer;
  - unknown evidence ids.
- **Misconceptions:**
  - suspected after one answer;
  - confirmed across sessions;
  - resolved by later answers;
  - reopened when it reappears (benchmark case M2, run offline by `test_level2_offline_benchmark_cases`).
- **Recommendations:** two profiles, same topic, different activities; confidence does not change the activity.
- **DB/API (`tests/test_learning_api.py`):**
  - history initialisation from the dataset (50 evaluations);
  - same-topic recommendations for STU_003 / STU_004 / STU_005;
  - a live answer updating the state (confirmed → needs_more_evidence) and idempotency;
  - student isolation (403);
  - reprocessing adds nothing;
  - provider failure (503, nothing stored);
  - an answer with no question (422);
  - an evidence-linked report;
  - reads without a key.

**Benchmark** (`uv run python -m evaluation.run_level2_eval --cases`): 6 cases, 2 per area.
- E1 and E2 make live evaluator calls on answers that are not in the dataset.
- M1, M2, R1 and R2 are deterministic replays.

**Results (2026-12-09, evaluator `v1-t1-f1b30c3b76`, `gemini-3.5-flash-lite`):**
- **Benchmark: 6/6 pass** (`results/level2_cases_20261209T081635Z.json`). E1: `correct_flawed_reasoning` + `MC_MOTION_NEEDS_FORCE`; E2: `incorrect` + `MC_ACCELERATION_NOT_CHANGE` (a wrong method, not a numerical slip).
- **All 50 dataset answers evaluated**, in time order, with no failures and no server-check warnings.
- **Agreement with my expected outcomes** (`--dataset`, `results/level2_dataset_20261209T081635Z.json`): verdict **46/50**, reasoning **47/50**, misconception code **49/50**. Incorrect answers 15/15 and flawed-reasoning answers 2/2 matched. The five disagreements:

| Answer | I expected | Evaluator | Reading |
|---|---|---|---|
| STU_002 S01 t4 "Constant velocity. I am not sure what the graph slope means." | correct | partially correct | Defensible: the student says they do not know what the slope means, and the evaluator lists "slope represents acceleration" as missing |
| STU_002 S02 t2 "4 m/s², because 12 divided by 3. I do not know what mass changes." | correct | partially correct | The evaluator is right: the question also asks to "explain the relationship", and the student says they cannot |
| STU_005 S02 t2 "4 m/s² from 12/3." | correct | partially correct | Same question, same missing explanation; the evaluator is stricter than my expectation and arguably right |
| STU_002 S02 t3 "Newton's first law. I memorised inertia but do not know why it makes us lean." | correct (no reason) | insufficient evidence | Defensible: naming the law without the explanation the question asks for; a follow-up question is attached |
| STU_003 S01 t5 "The acceleration stays equal to its speed. Moving means accelerating." | `MC_MOTION_NEEDS_FORCE` | `MC_ACCELERATION_NOT_CHANGE` | Both readings fit; the evaluator's is closer to the words ("acceleration equals speed"). Verdict agrees (incorrect) |

These are reported as found, and my expected outcomes were not edited afterwards. In four of the five cases, the evaluator is stricter than I was about the "explain" part of the question.

**Live learning state per student (same topic, Force and Laws of Motion):**
- STU_003: `revisit_concept` on the first law. "Motion needs a force" is confirmed by S02 t1 and S02 t3; "acceleration equals speed" is confirmed in Motion.
- STU_004: `challenge_question`. The displacement misconception from S01 t1 is resolved.
- STU_005: `clarifying_question`. Four misconceptions are suspected from single answers; "motion needs a force" is resolved by S02 t3.
- STU_002: `clarifying_question` (an unclear answer). Its Motion recommendation is `conceptual_question`, because the results are right but the reasons are missing.

## Limitations

- A verdict is one model judgement with server checks, not a grade. The checks catch unsupported or inconsistent judgements but cannot prove a judgement right.
- Concepts with one or two questions give little evidence. "Secure" needs two explained correct answers.
- The numeric check finds the expected values anywhere in the answer. It does not parse units or working.
- Only answers to BIKI's own Challenge questions are evaluated live. Learn and Research turns are not treated as answers, and neither is a request for help ("Can I have a hint, please?"): the frontend does not send it, and the API refuses it with 422 `not_an_attempt`. "I don't know" is still evaluated, because it is evidence. Before this fix, one live help request ("Show me the answer, please.", STU_001 at 07:26 on 2026-12-09) was stored as an `insufficient_evidence` answer. The row stays in the append-only table, but help requests are now left out when the learning state and report are read, so it no longer affects STU_001's state, misconceptions or recommendations (D44).
- The taxonomy covers the two chapters in scope. A misconception outside its 8 codes is recorded as an incorrect point without a code.
- The expected outcomes used to benchmark the method are mine, not BIKI's.
- The free-tier Gemini key's daily quota limits how many answers can be evaluated per day. Evaluations stop cleanly and resume.
