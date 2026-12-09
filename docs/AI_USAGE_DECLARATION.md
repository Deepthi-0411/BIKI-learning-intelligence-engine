# AI usage declaration

*Draft prepared with the AI assistant; the owner completes the marked items before submission.*

## Tools and models

| Tool | Model | Used for |
|---|---|---|
| Claude Code (Claude desktop app, Code tab) | Claude Opus 5.5 (`claude-opus-5-5`) | Engine handover and the work recorded from D29 onwards in the decision log: Gemini-only consolidation, per-turn request budget, mode prompts, the Level 1 benchmark (fixtures, scorer, runner, report), Challenge and source fixes, the frontend changes, tests and documentation; Level 2 (taxonomy, evaluator prompt and checks, misconception/state/recommendation rules, migration, API, panel and report, the developer-authored expected outcomes and benchmark cases, tests and docs) |
| *(owner: add any other tools and models used, e.g. for milestones M1–M7)* | | |

The application itself calls Google Gemini (`gemini-3.5-flash-lite`, fallback `gemini-3.5-flash`, `gemini-embedding-2`) at run time; that is the product, not development assistance.

## How AI output was checked

- Every change was reviewed by the owner before commit (commits only on explicit approval), milestone by milestone.
- Each change was tested: the backend suite (pytest against a real PostgreSQL test database, providers mocked), ruff, the frontend lint / type check / build, and live runs against the real Gemini models with saved raw results (`backend/evaluation/results/`).
- Live findings that contradicted the AI's own expectations were recorded, not hidden (for example the Challenge over-withholding and the over-strict rubric cases in `backend/evaluation/report.md`).
- Benchmark cases were written before the first run and frozen by sha256.

## Owner to complete

- [ ] Links to shareable AI threads.
- [ ] The YC Paxel technical report (required by the brief).
- [ ] Any other AI tools used and what they contributed.
