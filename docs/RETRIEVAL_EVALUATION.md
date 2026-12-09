# Retrieval Evaluation (Milestone 4)

> Raw result files from the retired Groq / Cohere period and superseded early runs were removed from `backend/evaluation/results/` on 2026-12-09 (D49). File names below that no longer exist are in Git history at commit `b4a15c1`.

Measured on 2026-12-07 with `gemini-embedding-2` at 768 dimensions over the 12 sources in
[SOURCE_INVENTORY.md](SOURCE_INVENTORY.md). The raw reports are in `backend/evaluation/results/`.

## Method

- **Probes:** `backend/evaluation/retrieval_probes.yaml`, 33 in total.
  - 25 answerable probes, phrased as a student would ask, not copied from the sources: 8 on NCERT Ch 4, 9 on NCERT Ch 6, and 8 on rockets that need NASA/ISRO evidence.
  - 8 off-topic probes that the corpus cannot answer. They include a near-domain physics question (Ohm's law).
- **Labels:** each answerable probe lists the evidence that answers it, as `SOURCE_ID#section` or a whole source. I checked every label against the extracted text before running the evaluation. A retrieved chunk counts as relevant when its source matches and the labelled section is among the sections the chunk covers. Because labels are tied to sections rather than chunk IDs, they stay valid when the chunk size changes.
- **Metrics** (top 5, over answerable probes):
  - recall@5: at least one relevant chunk in the top 5
  - hit@1
  - MRR@5
  - precision@5: the share of the top 5 that is relevant
- **Threshold τ:** compares the best score of each answerable probe with the best score of each off-topic probe.
- **How to run:**
  - `uv run python -m scripts.validate_retrieval` evaluates the ingested index through `app.retrieval.search`.
  - `--sweep 300 400 500` re-chunks in memory at each target size, with overlap fixed at 60 tokens.

## Results

| Chunk target (tokens) | Chunks | recall@5 | hit@1 | MRR@5 | precision@5 | Best score, answerable (min–max) | Best score, off-topic (min–max) | τ (gap midpoint) |
|---|---|---|---|---|---|---|---|---|
| 300 | 143 | 1.000 | 0.960 | 0.980 | 0.768 | 0.716–0.832 | 0.503–0.612 | 0.664 |
| **400 (chosen)** | **118** | **1.000** | **1.000** | **1.000** | **0.680** | **0.730–0.832** | **0.507–0.612** | **0.671** |
| 500 | 91 | 1.000 | 1.000 | 1.000 | 0.592 | 0.711–0.832 | 0.523–0.612 | 0.662 |

The stored index (400 tokens), evaluated through the real retriever, gives the same numbers as the in-memory 400 run.

## Decisions

- **Chunk size 400 tokens, overlap 60 (unchanged).**
  - All three sizes reach recall@5 = 1.0. 400 and 500 also put a relevant chunk first for every probe.
  - 400 has the widest margin between answerable and off-topic scores (0.118), against 0.113 for 300 and 0.099 for 500.
  - Precision@5 favours 300, partly by construction: smaller chunks put more pieces of the same section into the top 5. 300 also ranks one probe's relevant chunk second instead of first.
- **τ = 0.67** (`RETRIEVAL_MIN_SCORE`).
  - The groups are fully separable: the lowest answerable best score is 0.730 (P01, position on a straight line) and the highest off-topic one is 0.612 (O05, Ohm's law).
  - τ is the midpoint, leaving about 0.06 of margin on each side.
  - In M5, a question whose best chunk scores below τ gets `insufficient_evidence` instead of an answer.

## Re-evaluation after the move to Cohere `embed-v5.0-fast` (2026-12-07)

Same 118 chunks (400-token target), now embedded with Cohere `embed-v5.0-fast` at 768 dimensions (`search_document` / `search_query`). Reports: `retrieval_database_20261207T190233Z.json` (35 probes) and `retrieval_database_20261207T191403Z.json` (36 probes, with P28).

| Probe set | Model | recall@5 | hit@1 | MRR@5 | precision@5 | Best score, answerable | Best score, off-topic | Separable |
|---|---|---|---|---|---|---|---|---|
| 25 baseline | gemini-embedding-2 | 1.000 | 1.000 | 1.000 | 0.680 | 0.730–0.832 | 0.507–0.612 | yes (gap 0.118) |
| 25 baseline | embed-v5.0-fast | 1.000 | 0.920 | 0.960 | 0.640 | 0.307–0.716 | 0.093–0.308 | **no** (overlap 0.001) |
| 28 (+P26, P27, P28) | embed-v5.0-fast | 0.964 | 0.893 | 0.929 | 0.636 | 0.276–0.716 | 0.093–0.308 | no |

- **τ = 0.30.** P02 (distance vs displacement, in non-textbook words) scores 0.307; O05 (Ohm's law) 0.308. 0.30 refuses no baseline probe and drops 1 of 89 relevant top-5 chunks; it admits Ohm's law, which the model answered live as `insufficient_evidence`. At 0.67, 24 of 27 answerable probes would have been refused.
- **P28** ("Why do passengers lurch forward when a moving bus stops suddenly?") was added after the live M6 demo: Gemini retrieved Newton's first law (0.69) and NCERT §6.4 (0.67) for it; Cohere's top 5 contain no inertia chunk (best 0.276). Everyday-scenario wording is the weak spot of this model on this corpus.
- τ separates far less cleanly than before: on Cohere it mainly keeps clearly unrelated questions out; the model's own `out_of_scope` / `insufficient_evidence` judgement is the second guard.

## Hybrid retrieval and the concept query (2026-12-08)

The P28 gap is not lexical: the passages that explain "passengers lurch forward when the bus stops" (NCERT §6.3–6.4, NASA's Newton's laws pages) share no content word with it, and the only chunks that mention a bus, sudden stops or brakes are acceleration examples in chapter 4. Full-text search on the student's words therefore finds the wrong chunk first (the CH04 bus example ranks 1st), and the one inertia chunk it reaches (NCERT 6.4-003, full-text rank 2) has cosine 0.181, below τ. Lowering τ was ruled out by the brief and would admit off-topic questions. Two changes, both measured on the same 118 chunks with no re-embedding:

1. **Hybrid search.** Each query: pgvector cosine top-20 and PostgreSQL full-text top-20 (`to_tsvector('english')` over section title + text, computed per query; OR of the query's lexemes; `ts_rank_cd` normalised by document length), fused by weighted reciprocal rank (k = 60). τ = 0.30 is applied to every candidate's cosine, so full-text search reorders but never admits.
2. **Concept query.** When the student's own words score below 0.45 and no conversation rewrite formed the query, one generation call (Groq at the time, Gemini since D29; `prompts/query_expand.md`) returns `{in_scope, query}`, a short query in textbook terms; it is searched like the others and interleaved after the student's words. The prompt's example is unrelated to any probe (a loaded truck → momentum): an earlier draft used a bus example and was replaced before any number below was measured, so P28 was not tuned into the prompt.

`scripts.validate_retrieval --evidence` measures what passes the gate, in prompt order, as the tutor uses it (a probe with no evidence is a miss; an off-topic probe with any evidence is admitted). 28 answerable + 8 off-topic probes, τ = 0.30, top 5:

| Configuration | Report | recall@5 | hit@1 | MRR@5 | P@5 | Refused | Off-topic admitted |
|---|---|---|---|---|---|---|---|
| Cosine only (before) | `retrieval_evidence_20261208T021410Z` | 0.964 | 0.893 | 0.929 | 0.629 | P28 | O05 |
| Hybrid, no concept query | `retrieval_evidence_20261208T020119Z` | 0.964 | 0.929 | 0.946 | 0.579 | P28 | O05 |
| **Hybrid + concept query (default)** | `retrieval_evidence_20261208T020306Z` | **1.000** | **0.964** | **0.982** | 0.621 | none | O05 |

- **The concept query is what fixes P28**: its evidence is NCERT §6.4 (two chunks) and §6.5 and two NASA Newton's-laws pages ("object at rest remains at rest", the laws review), cosine 0.44–0.51 against the concept query, all above the unchanged τ. It ran for 4 probes (P01, P02, P11, P28: the paraphrased ones), not for textbook wording. Every off-topic probe was judged `in_scope: false`, so nothing was added for them. Baseline (25 probes) stays at recall@5 1.000.
- **Full-text fusion is a trade-off, not a clear win, on this corpus.** It raises hit@1 and MRR (the passage with the exact term moves up) and lowers precision@5 (lexically similar neighbours enter the top 5). Tried with cached concept queries (scratch grid, not a report): weight 0.3 / 0.5 / 1.0 and rank normalisation 0 / 1 / 2 / 8 / 32; length normalisation (2) at weight 0.3 had the best MRR (0.982 vs 0.964 without full-text search) and P@5 0.607 vs 0.671. That is the default; `RETRIEVAL_FTS_WEIGHT=0` restores cosine-only fusion.
- **O05 (Ohm's law) is still admitted at retrieval**, by its own words (cosine 0.308 to a Newton's-second-law chunk), exactly as before: neither change touches it, and its concept query is `out_of_scope`. The tutor model is the second guard (live result in the roadmap).
- Concept queries are model output and vary between runs (the scratch grid and the report used different runs with the same outcome for every probe).

## Back to `gemini-embedding-2` (2026-12-08, current)

Owner decision D29: Gemini only. The 118 chunks were **not** re-embedded: their original `gemini-embedding-2` vectors (still in `knowledge_chunks.embedding`) were checked against fresh API output for three chunks (cosine 1.000000 each) and copied into `chunk_embeddings` (`reembed_20261208T143334Z.json`, 1 API call). Same chunks (400-token target, 60 overlap), same prefixes as M4 (`title: … | text: …` / `task: search result | query: …`), hybrid retrieval and the concept query unchanged except that the concept query now runs on Gemini.

| Run | Report | recall@5 | hit@1 | MRR@5 | P@5 | Best, answerable | Best, off-topic | Separable |
|---|---|---|---|---|---|---|---|---|
| Cosine search, 28 + 8 probes | `retrieval_database_20261208T143413Z` | 1.000 | 1.000 | 1.000 | 0.693 | 0.691–0.832 | 0.507–0.612 | **yes** (gap 0.078) |
| Evidence (hybrid + concept query, τ 0.65) | `retrieval_evidence_20261208T143656Z` | 1.000 | 0.964 | 0.982 | 0.621 | — | — | refused: none; off-topic admitted: none |

- **τ = 0.65**, the midpoint of the gap (the script's suggestion was 0.651). The weakest answerable probe is P28, the bus/inertia question (0.691), which Gemini retrieves by its own words, unlike Cohere (0.276). The closest off-topic probe is still O05, Ohm's law (0.612), now refused at retrieval.
- **Concept query trigger 0.68** (`RETRIEVAL_EXPANSION_BELOW`): just below the weakest answerable probe, so no answerable probe needed a concept query in the evidence run (`expanded: []`); it remains a safety net for everyday phrasings weaker than the probe set.
- hit@1 is 0.964 in evidence mode against 1.000 for pure cosine: full-text fusion moves a lexically closer neighbour to rank 1 for one probe, as noted above for Cohere; recall is unchanged.

## Limitations

- **Small probe set (25 answerable, 8 off-topic), written by the developer who built the pipeline.** A perfect recall@5 here shows the corpus and the retriever cover these concepts. It does not establish performance on real student phrasing, Hinglish, misspellings or multi-part questions.
- **The off-topic probes are mostly far from physics.** Only O05 is near the domain, and it is also the closest to τ (refused at τ 0.65 on Gemini; it was admitted on Cohere). Near-domain questions outside the syllabus (for example electricity, or work and energy) are the likeliest to cross τ, and multi-turn follow-ups such as "what about without air?" need query rewriting first (M6).
- **τ is fitted to the embedding model, input prefixes and chunking (now 0.65 for `gemini-embedding-2`, above).** Changing any of them requires re-running `scripts.validate_retrieval` and updating `RETRIEVAL_MIN_SCORE`.
- **Some worked calculations in the NCERT PDFs extract as garbled number runs or as `[Equation … p. N]` placeholders.** Retrieval still finds the right section, but the answer step (M5) must cite the page rather than quote the equation.
