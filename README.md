# BIKI — an AI physics tutor for Class 9

BIKI helps CBSE Class 9 students learn physics: **motion** and **force and Newton's laws** (NCERT *Exploration*, 2026, Chapters 4 and 6).

It answers from the real textbook, not from memory. Every answer shows where it came from (chapter, section, page), so a student or teacher can check it. If the textbook doesn't cover something, BIKI says so instead of guessing.

> Everything in the full technical reference (every script, setting and API detail) is in **[docs/DETAILED_GUIDE.md](docs/DETAILED_GUIDE.md)**.

---

## What a student can do

| Mode | What BIKI does |
|---|---|
| **Learn** | Explains the idea in plain words with one example. Ask "why?" for the reasoning. |
| **Challenge** | Asks a question and gives hints, step by step. It never gives the answer away; it explains only after the student gets it right. Students can also bring their own textbook or exam questions. |
| **Research** | Answers first (with NASA / ISRO facts where they help), then links it to what the student learned in the textbook, adds BIKI's own inference (clearly marked) and an open question. |

BIKI also **checks each answer** a student gives in Challenge mode: correct, partly correct, incorrect, correct with flawed reasoning, or not enough evidence. It shows the reason and the textbook source for that judgement.

Each session keeps a separate conversation for each mode. A **New session** starts fresh.

---

## How it works

```mermaid
flowchart LR
  S[Student] --> UI[Web app<br>React + TypeScript]
  UI --> API[Backend<br>FastAPI]
  API --> DB[(Database<br>PostgreSQL + pgvector:<br>textbook passages, conversations)]
  API --> G[Google Gemini<br>writes the answer]
  G --> API --> UI
```

For each question:

1. **Understand the question.** If it is a follow-up ("what about in space?"), BIKI rewrites it using the earlier conversation.
2. **Find the right passages.** It searches the stored NCERT, NASA and ISRO text by meaning and by keywords, and keeps only close matches.
3. **Write the answer.** Gemini answers using only those passages, in the style of the chosen mode.
4. **Check the answer.** The server checks every citation against the passages, keeps Challenge hints honest, and flags anything unsupported.
5. **Show it.** The reply appears with its sources. **Show diagnostics** displays the model, time taken, tokens used and the passages found.

---

## Sources

| Source | Edition / date | Used for |
|---|---|---|
| [NCERT *Exploration* Grade 9, Ch 4: Describing Motion Around Us](https://ncert.nic.in/textbook/pdf/iesc104.pdf) | First Edition, April 2026 | Main source |
| [NCERT *Exploration* Grade 9, Ch 6: How Forces Affect Motion](https://ncert.nic.in/textbook/pdf/iesc106.pdf) | First Edition, April 2026 | Main source |
| NASA Glenn and NASA STEM (5 pages: Newton's laws, thrust, rockets) | 2010–2024 | Real-world examples |
| ISRO (5 pages: PSLV, GSLV, LVM3, Chandrayaan-3, CE-20 engine) | one dated 2025-02-08, the rest undated | Real-world examples |

The full list with links, dates and licence notes is in [docs/SOURCE_INVENTORY.md](docs/SOURCE_INVENTORY.md). The textbook PDFs are not stored in this repository; the setup downloads them from ncert.nic.in.

---

## Models

| Job | Model |
|---|---|
| Writing answers | `gemini-3.5-flash-lite` (backup: `gemini-3.5-flash` if the first is busy) |
| Searching by meaning | `gemini-embedding-2` |

Model names are set in `backend/.env`, never in the code. BIKI uses prompts and retrieval; the models are not fine-tuned.

---

## Run it on your computer

**You need:** Docker Desktop, [uv](https://docs.astral.sh/uv/) (installs Python for you), Node.js, and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

**1. Settings.** Copy the example files, then put your own database password in `.env` and your Gemini key in `backend/.env`. Never commit these files.

```bash
cp .env.example .env
cp backend/.env.example backend/.env
```

**2. Start the database.**

```bash
docker compose up -d
```

**3. Set up the backend and load the data** (run once).

```bash
cd backend
uv sync
uv run alembic upgrade head
uv run python -m scripts.import_student_dataset
uv run python -m scripts.acquire_sources
uv run python -m scripts.ingest
```

**4. Start the backend.**

```bash
cd backend
uv run uvicorn app.main:app --reload --port 8000
```

**5. Start the web app** (in a second terminal) and open http://localhost:5173.

```bash
cd frontend
npm install
npm run dev
```

**Tests:** `cd backend && uv run pytest` (needs the database running; Gemini is mocked, so it uses no quota). Frontend: `npm run lint`, `npm run typecheck`, `npm run build`.

---

## Using the app

1. Pick a **student** and a **session**, or press **New session**. The two older sessions per student are read-only history from the supplied dataset.
2. Pick a **mode**: Learn, Challenge or Research.
3. Type a question and press **Send**. The source line under each reply shows where it came from.
4. **Show diagnostics** shows how the answer was made.
5. The **Student answer evaluation** panel lists the student's evaluated Challenge answers for this session.
6. The **Learning progress** panel shows the recommended next step and any misconceptions, from all of the student's sessions.

If something fails (for example Gemini is busy), the question is kept and **Retry** sends it again.

---

## API

The backend has 14 endpoints, for example `POST /sessions/{id}/messages` to send a question. All of them are listed in [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md), and while the backend runs you can try them at http://localhost:8000/docs.

---

## How well it works

Measured on real Gemini runs (details in [backend/evaluation/report.md](backend/evaluation/report.md) and [docs/LEARNING_INTELLIGENCE.md](docs/LEARNING_INTELLIGENCE.md)):

- **Level 1 test (9 cases, 24 turns):** 22 of 24 turns passed. All 21 answered turns cited the right textbook or NASA / ISRO source.
- **Compared with Gemini alone (no textbook search):** both answer about equally well, but only BIKI's answers can be checked against a source.
- **Answer checking (Level 2):** all 6 test cases pass; BIKI's verdict matched the expected verdict on 46 of 50 dataset answers.

---

## Putting it online

- **Free option:** Vercel for the app and backend plus a free Neon database. Steps: [Deploy to Vercel](docs/DETAILED_GUIDE.md#deploy-to-vercel-optional). Before deploying, put your backend's address in `frontend/vercel.json`.
- **Google Cloud option:** Cloud Run (backend), Cloud Storage (web app), Cloud SQL (database). About **$12–15 a month** for 1,000 questions; details in [GCP mapping and cost](docs/DETAILED_GUIDE.md#gcp-mapping-and-approximate-cost).

A public link uses your Gemini key's quota for every visitor.

---

## Main decisions

- **Answers come from the textbook**, with every citation checked by the server.
- **Only Gemini**, with a backup model and a limit on requests per question to protect the quota.
- **One database** (PostgreSQL with pgvector) for passages, conversations and answer checks.
- **Hints, not answers,** in Challenge mode.

Every decision with its reason: [docs/architect-review/DECISION_LOG.md](docs/architect-review/DECISION_LOG.md).

## Limitations

- **Free Gemini keys have daily limits.** When they run out, BIKI says "try again" rather than inventing an answer.
- **Only two chapters** are loaded (motion and forces). Questions on other topics are politely refused.
- **Retrieval can still miss** a passage now and then (for example Newton's first law for some everyday questions).
- **Answer checks are one AI judgement** with server checks, not a teacher's grade.
- **No login.** Use only the synthetic students supplied, never real student data.

## Troubleshooting

- **Database password error:** the password in `.env` must be the one used the first time the database started.
- **Tests can't reach the database:** run `docker compose up -d` first.
- **Gemini errors or "try again":** wait a minute (per-minute limit) or until the next day (daily limit).

More fixes: [Troubleshooting](docs/DETAILED_GUIDE.md#troubleshooting).

## More documents

[Detailed guide](docs/DETAILED_GUIDE.md) · [Architecture](docs/TECHNICAL_ARCHITECTURE.md) · [Assessment analysis](docs/ASSESSMENT_ANALYSIS.md) · [Answer checking (Level 2)](docs/LEARNING_INTELLIGENCE.md) · [Test report](backend/evaluation/report.md) · [Final check](docs/FINAL_CHECK.md) · [Demo script](docs/DEMO_SCRIPT.md) · [AI usage declaration](docs/AI_USAGE_DECLARATION.md)
