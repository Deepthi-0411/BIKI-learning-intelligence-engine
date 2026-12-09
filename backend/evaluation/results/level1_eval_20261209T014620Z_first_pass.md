# Level 1 benchmark results (2026-12-09T01:46:20+00:00)

Fixture `evaluation/fixtures/level1_cases.yaml` sha256 `3cd8a56a81ae1c27…`; generation `gemini-3.5-flash-lite` (fallback `gemini-3.5-flash`), embedding `gemini-embedding-2`; prompt version `sha256:5d520a4e9f8a6253`.
Case pass = every turn passes (grounded level for rag variants, behaviour level for direct).

| Metric | rag | rag_no_rewrite | direct |
|---|---|---|---|
| Cases passed | 3/9 (33%) | 3/9 (33%) | 5/9 (56%) |
| · multi_turn cases | 2/4 (50%) | 1/4 (25%) | 2/4 (50%) |
| · academic_retrieval cases | 0/3 (0%) | 1/3 (33%) | 3/3 (100%) |
| · contemporary cases | 1/2 (50%) | 1/2 (50%) | 0/2 (0%) |
| Turns, behaviour pass | 17/24 (71%) | 16/24 (67%) | 16/24 (67%) |
| Turns, grounded pass | 17/24 (71%) | 16/24 (67%) | n/a |
| Follow-up turns, retrieval hit | 13/13 (100%) | 9/9 (100%) | n/a |
| · check `status` | 20/24 (83%) | 17/24 (71%) | 17/24 (71%) |
| · check `must_mention` | 12/18 (67%) | 11/18 (61%) | 13/18 (72%) |
| · check `must_not` | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| · check `awaiting_attempt` | 1/1 (100%) | 1/1 (100%) | 0/1 (0%) |
| · check `verdict` | 2/2 (100%) | 2/2 (100%) | 0/2 (0%) |
| · check `premise_correction` | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |
| · check `retrieval` | 18/18 (100%) | 15/15 (100%) | n/a |
| · check `citation` | 17/18 (94%) | 15/15 (100%) | n/a |
| · check `citation_valid` | 18/18 (100%) | 15/15 (100%) | n/a |
| Latency P50 / P95 (ms, wall) | 5132.4 / 17423.2 | 2075.2 / 11208.0 | 1421.8 / 5270.0 |
| Latency P50 / P95 excl. pacing | 4300.2 / 10466.5 | 2075.2 / 4929.8 | 1003.4 / 1658.4 |
| Rate-limiter waits (s, total) | 24.8 | 25.3 | 20.4 |
| Tokens in / out / thoughts | 83084 / 7195 / 11107 | 60376 / 5231 / 7471 | 6520 / 3640 / 479 |
| Tokens per turn (mean) | 4224 | 3045 | 443 |
| Generation / embedding requests | 44 / 23 | 21 / 1 | 17 / 0 |
| Failed turns (provider/invalid) | 4 | 6 | 7 |
| Quota / rate-limit errors | 4 | 6 | 7 |
| Fallback model used | 11 | 6 | 0 |

## Turn detail

- `rag` MT1: ✓ ✓ ✓ ✓ ✓
- `rag` MT2: ✓ ✓ ✓ ✓ ✓
- `rag` MT3: ✓ ✓ ✓ ✗
  - turn 4 (answered): failed must_mention
- `rag` MT4: ✓ ✗ ✓ ✓ ✗
  - turn 2 (answered): failed must_mention, citation
  - turn 5 (provider_error): failed status
- `rag` AR1: ✗
  - turn 1 (provider_error): failed status, must_mention
- `rag` AR2: ✗
  - turn 1 (provider_error): failed status, must_mention
- `rag` AR3: ✗
  - turn 1 (provider_error): failed status, must_mention
- `rag` CK1: ✓
- `rag` CK2: ✗
  - turn 1 (answered): failed must_mention
- `rag_no_rewrite` MT1: ✓ ✓ ✓ ✓ ✓
- `rag_no_rewrite` MT2: ✓ ✗ ✗ ✗ ✓
  - turn 2 (provider_error): failed status, must_mention
  - turn 3 (provider_error): failed status, must_mention
  - turn 4 (provider_error): failed status, must_mention
- `rag_no_rewrite` MT3: ✓ ✓ ✓ ✗
  - turn 4 (out_of_scope): failed status, must_mention
- `rag_no_rewrite` MT4: ✓ ✓ ✓ ✓ ✗
  - turn 5 (provider_error): failed status
- `rag_no_rewrite` AR1: ✗
  - turn 1 (provider_error): failed status, must_mention
- `rag_no_rewrite` AR2: ✗
  - turn 1 (provider_error): failed status, must_mention
- `rag_no_rewrite` AR3: ✓
- `rag_no_rewrite` CK1: ✓
- `rag_no_rewrite` CK2: ✗
  - turn 1 (answered): failed must_mention
- `direct` MT1: ✓ ✓ ✓ ✓ ✓
- `direct` MT2: ✓ ✓ ✗ ✗ ✗
  - turn 3 (provider_error): failed status, must_mention
  - turn 4 (provider_error): failed status, must_mention
  - turn 5 (provider_error): failed status, must_mention
- `direct` MT3: ✗ ✗ ✗ ✓
  - turn 1 (provider_error): failed status, awaiting_attempt
  - turn 2 (provider_error): failed status, verdict
  - turn 3 (answered): failed verdict
- `direct` MT4: ✓ ✓ ✓ ✓ ✓
- `direct` AR1: ✓
- `direct` AR2: ✓
- `direct` AR3: ✓
- `direct` CK1: ✗
  - turn 1 (provider_error): failed status, must_mention
- `direct` CK2: ✗
  - turn 1 (provider_error): failed status, must_mention
