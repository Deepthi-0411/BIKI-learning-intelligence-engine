# BIKI Academic AI: frontend

The **AI Learning Playground** for the B.I.K.I. CBSE Class 9 Physics tutor: a React + TypeScript
single-page app that talks to the FastAPI backend in `../backend`. Every answer, citation, score and
diagnostic shown comes from the backend; the frontend has no hard-coded AI output.

Stack: Vite 8, React 19, TypeScript, Tailwind CSS 4, shadcn/ui-style primitives (cva + tailwind-merge,
in `src/components/ui`), Lucide icons, one Axios client (`src/services/api.ts`), react-markdown with
KaTeX for answers. No router: the app is a single screen.

## Run it

1. Start Postgres and the backend (from `backend/`, see its README):

   ```powershell
   uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

2. Start the frontend (from `frontend/`):

   ```powershell
   npm install
   ```

   ```powershell
   npm run dev
   ```

   Open http://localhost:5173. The Vite dev server proxies `/api/*` to the backend
   (`BIKI_BACKEND_URL`, default `http://127.0.0.1:8000`), so the browser makes same-origin requests and
   the backend needs no CORS change.

Other scripts: `npm run build` (tsc + vite build), `npm run preview` (serves `dist/` with the same
proxy), `npm run typecheck`, `npm run format`.

### Configuration

See `.env.example`. Only `VITE_*` variables reach the browser:

| Variable | Default | Meaning |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `/api` | API base URL. Keep `/api` to use the proxy. |
| `VITE_MESSAGE_TIMEOUT_MS` | `120000` | Client timeout for a tutor reply (backend deadline: 90 s). |
| `BIKI_BACKEND_URL` | `http://127.0.0.1:8000` | Where the dev/preview proxy forwards `/api` (not shipped). |

Provider keys (Groq, Cohere) stay in `backend/.env`; the frontend never sees them.

## Backend endpoints used

All of them exist in `backend/app/api/`; the TypeScript types in `src/types/api.ts` mirror
`backend/app/schemas/` (`sessions.py`, `conversation.py`, `tutor.py`, `health.py`).

| UI | Endpoint |
| --- | --- |
| Header status | `GET /health/ready`, `GET /health/models` |
| Student selector | `GET /students` |
| Session selector | `GET /students/{id}/sessions` |
| New session | `POST /sessions` (`student_id`, optional `topic`) |
| Conversation history | `GET /sessions/{id}/messages?student_id=` |
| Send / retry | `POST /sessions/{id}/messages` (`student_id`, `content`, `mode`, `client_message_id`) |
| Diagnostics of a stored reply | `GET /sessions/{id}/diagnostics?message_id=&student_id=` |

`GET /sources/{source_id}` is wrapped in the client but not used by the UI: citations already carry
title, publisher, chapter, section, pages and URL.

## How it behaves

- **Multi-turn**: messages go to the selected session; the backend builds history, rewrites the
  query and answers. Learn / Challenge / Research is sent as `mode` with every message.
- **Idempotent retry**: each message gets a UUID `client_message_id`. A failed turn (timeout, 5xx,
  429, `message_in_progress`, or a 200 reply with `provider_error` / `invalid_output`) shows a Retry
  button that resends the **same** key, content and mode, so the backend never stores the message
  twice. When the backend reports `retry_after_s` (Groq 429), Retry is disabled until it has passed.
  The key of the last unanswered turn is also kept in `localStorage` per session, so Retry still
  works after a page reload.
- **States**: loading, empty, error (with retry), read-only historical sessions (imported dataset),
  `insufficient_evidence`, `out_of_scope`, `clarification_needed`, `provider_error`,
  `invalid_output`, rate limits, timeouts, unreachable backend.
- **Diagnostics** (right column) for the selected BIKI reply: model id and fingerprint, total
  latency, input/output tokens, per-stage latency, attempts, errors, query rewrite, retrieval method
  and queries, NCERT citations (chapter / section / pages), supplementary sources (title / URL), and
  every retrieved chunk with cosine, vector/full-text ranks and RRF. A field the backend did not
  report shows as "unavailable". Replies received in this browser session also show evidence
  excerpts; stored replies (from `GET …/diagnostics`) have no excerpts.
- **Level 2 / Learning intelligence** is shown only as a labelled future extension: the backend has
  no Level 2 endpoints, so no results are displayed.
- **Responsive**: two columns from 768 px (narrower diagnostics column on tablets), one column
  below that, with a "Diagnostics" button that scrolls to the panel.

## Known limitations

- The stored timeline does not include `awaiting_student_attempt` / `hint_level`, so after a reload
  the Challenge "waiting for your attempt" hint only appears for replies received in this browser
  session.
- Some stored replies (seen with `method: "vector"`) have an empty `retrieval.chunks` list, so no
  per-chunk scores exist for them; the panel says so and lists the cited chunk IDs instead.
