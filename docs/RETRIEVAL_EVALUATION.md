# Retrieval Evaluation (Milestone 4)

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

## Limitations

- **Small probe set (25 answerable, 8 off-topic), written by the developer who built the pipeline.** A perfect recall@5 here shows the corpus and the retriever cover these concepts. It does not establish performance on real student phrasing, Hinglish, misspellings or multi-part questions.
- **The off-topic probes are mostly far from physics.** Only O05 is near the domain, and it is also the closest to τ. Near-domain questions outside the syllabus (for example electricity, or work and energy) are the likeliest to cross τ, and multi-turn follow-ups such as "what about without air?" need query rewriting first (M6).
- **τ is fitted to this embedding model, prompt prefixes and chunking.** Changing any of them requires re-running `scripts.validate_retrieval` and updating `RETRIEVAL_MIN_SCORE`.
- **Some worked calculations in the NCERT PDFs extract as garbled number runs or as `[Equation … p. N]` placeholders.** Retrieval still finds the right section, but the answer step (M5) must cite the page rather than quote the equation.
