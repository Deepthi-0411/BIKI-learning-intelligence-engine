# Demo script (≤ 3 minutes)

Run locally first: `docker compose up -d`, backend and frontend (README "Run it on your computer", steps 4 and 5). Use a paid or fresh Gemini key so quota limits do not interrupt the recording.

| Time | Show | What to point out |
|---|---|---|
| 0:00–0:15 | Terminal with the three processes, then http://localhost:5173 | Local execution; *Tutor available 24/7* = backend + database ready |
| 0:15–1:15 | STU_001 → **Learn** → "What is Newton's third law?" → "How does that make a rocket move?" → "Does it work in space with no air?" → "Give me an ISRO example" | Context kept across four exchanges (the demonstration scenario); short answers with examples; source line with NCERT, NASA and ISRO; open **Show diagnostics** once: model, latency, tokens, evidence ids and scores, page / URL references |
| 1:15–1:45 | **Research** → "How do seat belts relate to inertia?" | Textbook vs NASA / ISRO vs inference kept apart; *Beyond the textbook*; publication date in the source line |
| 1:45–2:20 | **Challenge** → "Test me on Newton's third law" → a partial answer → **Give me a hint** → a corrected answer | Evaluates each attempt; Partly correct; hint count; BIKI never gives the answer away (type "show me the answer" to show it offers a smaller step instead); the attempt appears in the Learning intelligence panel |
| 2:20–2:45 | "What is the capital of France?"; then stop the backend, send a question, restart, **Retry** | Unsupported query state; failure path; retry without a duplicate |
| 2:45–3:00 | `backend/evaluation/report.md` | 9-case benchmark, RAG vs direct, P50 / P95, known failures |

**Level 2, milestone A** (replace the Research segment, 1:15–1:45): select **STU_005** → Student answer evaluation: filter by each verdict; open *Correct, flawed reasoning* ("6 N, because a force is always needed to keep a body moving": ✓ "6 N", ✗ the reason, NCERT 6.5) and *Not enough evidence* ("action reaction": missing ideas, *Not certain*, follow-up question); then **Challenge** → answer BIKI's question and show the new evaluation open at the top.

**Level 2, later milestones** (when the full panel returns): select **STU_003** → Learning intelligence: the confirmed *motion needs a force* misconception with its three answers (S01 t5, S02 t1, S02 t3) and the recommendation *Revisit the concept* with the NCERT link; switch to **STU_004**: same topic, *Try a harder question*, and the resolved displacement misconception with its history; press **Start this activity**, answer BIKI's question, and show the new evaluation appear in the panel; open **Report**.
