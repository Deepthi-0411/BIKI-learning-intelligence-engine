# Level 1 benchmark report (M8)

**Run:** 2026-12-09, 01:46–02:12 UTC, on the real models. **Raw results:** `results/level1_eval_20261209T014620Z.json` (generated table: `results/level1_eval_20261209T014620Z.md`; first pass before the reruns: `…_first_pass.json` / `.md`).
**Fixture:** `fixtures/level1_cases.yaml`, sha256 `3cd8a56a81ae1c277b935243a94890586e92930b58d15ea5616e8eeb6f73e81d`. The fixture was written before the first run and has not changed since; the hash is stored in the results file, and `--resume` refuses a changed fixture. It has 9 cases: 4 multi-turn (19 turns), 3 academic retrieval and 2 contemporary, 24 turns in total. None of its questions is one of the questions used for tuning (a test checks this).
**System:** generation `gemini-3.5-flash-lite`, with `gemini-3.5-flash` as the fallback; embedding `gemini-embedding-2` (768 dims); τ 0.65; top-k 5; `TUTOR_MAX_GENERATION_REQUESTS=4`; `GEMINI_REQUESTS_PER_MINUTE=10`; 8 history messages; prompt version `sha256:5d520a4e9f8a6253` (the D34 prompts).

## Variants

| Variant | What it is |
|---|---|
| `rag` | The production path, `ConversationService.post_message`: history, query rewrite, hybrid retrieval, citations, validation |
| `rag_no_rewrite` | The same, except the rewriter is a pass-through, so only the student's own words are embedded |
| `direct` | The same model, mode and conversation history, with no retrieval. It answers from its own knowledge and cannot cite |

## Scoring

Every check is automatic; the rules are in `scoring.py`.
- **Behaviour** checks status, required content, forbidden content and mode expectations (verdict line, awaiting attempt, premise correction).
- **Grounded** is behaviour plus three more checks:
  - retrieval hit: an expected source chunk is in the evidence;
  - citation hit: an expected source is cited;
  - citation validity: at least one citation, and no invalid marker removed.
- A **case** passes when every turn passes. That is the grounded level for the rag variants and the behaviour level for `direct`.

## Results

| Metric | rag | rag_no_rewrite | direct |
|---|---|---|---|
| Cases passed | **7/9** | 5/9 | 8/9 |
| · multi-turn | 3/4 | 1/4 | 3/4 |
| · academic retrieval | 3/3 | 3/3 | 3/3 |
| · contemporary | 1/2 | 1/2 | 2/2 |
| Turns, behaviour pass | 22/24 (92%) | 20/24 (83%) | 23/24 (96%) |
| Turns, grounded pass | **22/24 (92%)** | 20/24 (83%) | n/a: no sources |
| Status correct (answer / clarify / refuse as expected) | **24/24** | 21/24 | 24/24 |
| Answered turns citing an expected source | **21/21** | 19/19 | 0: cannot cite |
| Citation validity (answered turns) | **21/21** | 20/20 | n/a |
| Latency P50 / P95, wall clock | 4.6 s / 17.4 s | 3.2 s / 11.2 s | 1.6 s / 3.9 s |
| Latency P50 / P95, excluding rate-limiter waits | 4.1 s / 10.5 s | 2.5 s / 5.0 s | 1.3 s / 2.1 s |
| Tokens per turn, mean (in + out + thinking) | 4,802 | 4,165 | 735 |
| Tokens in / out / thinking, total | 96,651 / 8,292 / 10,298 | 83,140 / 7,343 / 9,473 | 10,881 / 5,248 / 1,519 |
| Generation requests (per turn) | 46 (1.9) | 29 (1.2) | 25 (1.0) |
| · of which rewrite / concept query / answer | 14 / 2 / 30 | 0 / 5 / 24 | 0 / 0 / 25 |
| Fallback model used (final runs) | 5 | 0 | 0 |
| Failed turns in the final runs | 0 | 0 | 0 |

Denominators differ between checks because a check counts only where it applies. For example, citation checks count only answered turns, and verdict checks count only Challenge attempts.

**Read with care:**
- Each case was run once per variant (n = 1), so a difference of one or two turns is within run-to-run noise.
- There is direct evidence of that noise. `rag` MT4 turn 2 failed in the first pass and passed on the rerun. `rag_no_rewrite` MT4 turn 1 asked for clarification in the first pass and answered on the rerun.

## Findings

**1. Grounding is where RAG wins: every answered `rag` turn cites the right source, and every citation is valid.**
- All 21 answered `rag` turns cite a chunk from the source in the rubric. Examples:
  - NCERT §4.1.4 for the acceleration sum (AR2);
  - §4.1.2 for distance versus displacement (MT2);
  - the ISRO CE20 page for CK1.
- The validator removed no citation marker as invalid.
- `direct` gives fluent and mostly correct answers, but nothing in them can be checked. In CK1 it describes the CE20 propellants and links the LVM3 to Chandrayaan-3 with no source. `rag` states only the dated ISRO fact its evidence contains and cites the ISRO page for it.

**2. The query rewrite is what keeps follow-ups answerable.**
- Without it, 2 follow-ups were wrongly refused:
  - MT2 turn 2, "Can the second one be zero even when the first one isn't?", got `insufficient_evidence`.
  - MT3 turn 4, "What's the formula for it, then?", had a best cosine of 0.6497, under τ 0.65, and got `out_of_scope`.
- `rag` rewrote the first two as "Can displacement be zero when distance is not zero" and "formula for Newton's second law of motion", and answered both correctly with citations.
- This shows up in the status check (24/24 against 21/24) and in multi-turn cases (3/4 against 1/4). Of the three misses, MT4 turn 1 has nothing to do with the rewrite (finding 4); the other two are these follow-ups. It does not show up in "retrieval hit", which counts only turns that were answered.

**3. The keyword rubric cannot separate grounded answers from answers from memory.**
- `direct` scores 23/24 on behaviour against `rag`'s 22/24, because Class 9 mechanics is well inside the model's own knowledge.
- The benchmark therefore supports a narrower claim than "RAG answers better": RAG answers about as well, and its answers are verifiable, held to the syllabus and attributed. The cost is about 6.5× the tokens and 3× the median latency.
- Part of the latency gap is pacing: 24 s of rate-limiter waits in total for `rag`.

**4. Real defects found (both rag variants).**
- **Challenge mode withholds too long** (MT3 turn 4). The student's attempt has already been judged **Correct.**, and they ask "What's the formula for it, then?". `rag` asks another question instead of giving F = ma. `direct` gave the formula. The Challenge prompt should give the answer once the student has answered correctly or asks for it directly.
- **First-law retrieval gap** (CK2, "Why does a spacecraft keep moving … after its engines are switched off?"). Retrieval returned rocket and thrust chunks (best 0.710) and no NCERT §6.4 chunk or NASA first-law chunk. The model said the textbook "does not explicitly state" the answer and labelled its inference, which is honest. But it never named the first law, so the turn failed. This is the open retrieval issue already logged under D34.
- **Vague questions sometimes pass τ** (MT4 turn 1, "How does it work?", with no history). Best cosine 0.6646 is above τ 0.65, so evidence about rockets was kept. In 4 of the 5 rag-variant runs of this turn the model asked for clarification, as it should. In the fifth (`rag_no_rewrite`, second rerun) it explained rocket engines. A rewrite cannot help here: it is the first turn, with no history.

**5. Rubric limitation, recorded but not changed.**
- MT4 turn 2 (seat belt) expects "inertia / first law". In the first pass, `rag` explained it through NCERT §6.5: a longer stopping time means a smaller force. That is where NCERT itself discusses seat belts, so the answer was correct and the rubric was too narrow.
- That attempt is in `superseded_runs` because the case was rerun after a quota failure at turn 5; the rerun answer passed. The fixture stays frozen, so the rubric is noted here, not edited.

## Reliability and quota

**First pass:** 18 of 72 turns were lost, all as `provider_error` / `quota_exhausted`:
1. `gemini-3.5-flash-lite` returned many HTTP 503/504 errors (server overloaded).
2. The router moved those requests to `gemini-3.5-flash`.
3. Flash then hit its free-tier daily limit: quota id `GenerateRequestsPerDayPerProjectPerModel-FreeTier`, retry-after 22,226 s, about 6.2 h.
4. From then on, the 900 s cooldown refused later turns locally whenever flash-lite was also unavailable (`generation_not_sent: quota_cooldown`), with no request sent. This worked as designed: no request storm, and no retries against an exhausted quota.

**Reruns:** with `--rerun-failed`, two more passes reran only the cases a provider failure had cut short.
- The rule is mechanical: a run is rerun only if a turn ended in `provider_error`, `invalid_output` or `runner_error`. A wrong answer is never rerun.
- A multi-turn case is rerun whole, because later turns depend on earlier replies.
- 16 runs are superseded. They are kept in the results file and listed in the generated table.
- The final runs have no failed turn.

**What this means for a demo or submission run:** on the free tier, one full benchmark (about 100 generation requests) is enough to use up the fallback model's daily quota when flash-lite is overloaded. Two options for the owner to decide:
- a paid-tier key;
- running the benchmark and the demo on different days (the quota resets about 6 h after it runs out).

## Caveats

- **Embedding cache:** `rag` ran first, so `rag_no_rewrite` found most query vectors in the local embedding cache (1 embedding request). Embedding request counts are therefore not comparable across variants; generation requests and tokens are.
- **Live sessions:** the runs created live sessions for STU_002 and STU_004 labelled "M8 eval …". They are visible in the UI; nothing existing was changed.
- **Latency:** wall-clock time includes database writes and pacing. The "excluding rate-limiter waits" row subtracts only the waits recorded in the attempt log.

## Recheck after D36 (2026-12-09, `results/level1_eval_20261209T022813Z.json`, `rag` only, MT1 + MT3)

- MT3 (Challenge) now passes 4/4. Turn 4 gives F = ma with its units after the correct attempt, which fixes the defect in finding 4. `\text{N}` and `\text{kg}` came through intact, so the LaTeX repair works.
- MT1 turn 3 failed `must_mention` with a correct answer: "rockets … do not need surrounding air", while the rubric lists "does not need". This is the same kind of too-narrow rubric as finding 5. The fixture stays frozen.

## Recheck on the final prompts (D36–D39), 2026-12-09, `results/level1_eval_20261209T032758Z.json` (partial)

`rag` only, all 9 cases, after the Learn, Challenge, Research and source changes.

- **Not executed:** 9 of 24 turns. Both Gemini models had used up the free tier's **daily** quota after the day's live checks (`quota_exhausted`; the server then sends nothing and marks the turn retryable: `generation_not_sent: quota_cooldown`). These turns are provider failures, not wrong answers. Rerun them after the daily reset with `uv run python -m evaluation.run_eval --resume evaluation/results/level1_eval_20261209T032758Z.json --rerun-failed`.
- **Executed: 15 turns, 12 passed.**
  - MT1, the demonstration chain (Newton's third law → rocket thrust → vacuum → ISRO launch vehicle), passed 5/5 with the shorter Learn answers.
  - AR3 and CK1 passed; MT3 turns 3–4 passed; MT4 turn 3 correctly reported insufficient evidence.
- **The 3 answered failures are not regressions.**
  - MT3 turn 2: turn 1 failed on quota, so no Challenge question was open; BIKI took the attempt as a new question and asked a guiding question instead of giving a verdict.
  - MT4 turn 1 ("How does it work?" with no context) and CK2 (first-law retrieval) are the known defects in findings 3 and 2.

## Next steps suggested by these results

1. ~~Challenge mode: give the answer once the student has answered correctly or asks for it directly (MT3 turn 4).~~ Done in D36.
2. First-law retrieval for "keeps moving / no force" questions (CK2): concept-query wording or an FTS boost for §6.4.
3. A vague first-turn question gate, for example a pronoun-only question with no history goes to `clarification_needed` before retrieval (MT4 turn 1).
4. Then Level 2: answer evaluation, misconceptions and recommendations.
