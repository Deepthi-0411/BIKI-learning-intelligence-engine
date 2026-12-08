"""Real-model multi-turn run (M6 acceptance): the rocket chain and one question in all three modes.

Usage (from backend/, needs GROQ_API_KEY and COHERE_API_KEY, the Docker DB, the re-embedded index
and imported students):
    uv run python -m scripts.chat_demo                      # student STU_003
    uv run python -m scripts.chat_demo --student STU_001 --pause-s 2

What it does, through the same ConversationService the API uses:

1. Rocket chain in ONE new live session (Learn mode):
   Newton's third law -> how a rocket moves -> "without air?" -> "an ISRO example".
   For each turn it prints how the retrieval query was formed (rewrite), the evidence kept
   (source categories, chunk IDs), the status and the citations, then checks what the roadmap
   asks: turn 3 retrieves vacuum/thrust evidence, turn 4 retrieves ISRO evidence.
2. The same question in three new sessions, one per mode (Learn, Challenge, Research), to show
   the modes behave differently (Challenge should ask instead of answering).

It creates new live sessions for the student in the development database (labelled
"Live session ..."); nothing existing is changed. A JSON record with every answer and diagnostic
is written to evaluation/results/. These are real model calls, so results vary between runs.

Exit codes: 0 all checks passed, 1 a check failed or a turn did not answer, 2 configuration error.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import BACKEND_DIR, Settings
from app.schemas.conversation import PostMessageRequest, TutorResponse

RESULTS_DIR = BACKEND_DIR / "evaluation" / "results"
CHAIN = [
    "What does Newton's third law of motion say?",
    "How does that explain how a rocket moves upward?",
    "But how can it work in space, where there is no air?",
    "Give me an ISRO example.",
]
MODE_QUESTION = "Why do passengers lurch forward when a moving bus stops suddenly?"


def _turn_record(label: str, question: str, r: TutorResponse) -> dict[str, Any]:
    d = r.diagnostics
    return {
        "label": label,
        "question": question,
        "mode": r.mode,
        "status": r.status,
        "rewrite": d.rewrite.model_dump() if d.rewrite else None,
        "retrieval_query": d.retrieval.query,
        "retrieval_queries": d.retrieval.queries,
        "history_turns": d.history_turns,
        "evidence": [
            {
                "id": e.evidence_id,
                "chunk_id": e.chunk_id,
                "category": e.category,
                "score": e.score,
                "cited": e.cited,
            }
            for e in r.evidence
        ],
        "citations": [f"{c.evidence_id}:{c.chunk_id}" for c in r.citations],
        "awaiting_student_attempt": r.awaiting_student_attempt,
        "hint_level": r.hint_level,
        "answer": r.answer,
        "premise_correction": r.premise_correction,
        "contemporary_connection": r.contemporary_connection,
        "model_used": d.model_used,
        "attempts": d.attempts,
        "error_category": d.error_category,
        "warnings": d.warnings,
        "latency_ms": d.latency_ms,
        "message_id": str(r.message_id),
        "session_id": r.session_id,
    }


def _print_turn(out: Callable[[str], None], rec: dict[str, Any]) -> None:
    rw = rec["rewrite"] or {}
    out(f"\n--- {rec['label']} [{rec['mode']}] {rec['question']}")
    out(
        f"    rewrite: {rw.get('method')} -> {rec['retrieval_query']!r}"
        + (f" ({rw['fallback_reason']})" if rw.get("fallback_reason") else "")
    )
    cats = ", ".join(f"{e['id']}:{e['category']}:{e['score']}" for e in rec["evidence"]) or "none"
    out(f"    evidence: {cats}")
    out(
        f"    status {rec['status']} | citations {rec['citations']} | history {rec['history_turns']} turns | "
        f"attempts {rec['attempts']} | awaiting_attempt {rec['awaiting_student_attempt']}"
    )
    out("    answer: " + rec["answer"][:400].replace("\n", " ") + ("..." if len(rec["answer"]) > 400 else ""))
    if rec["warnings"]:
        out(f"    warnings: {rec['warnings']}")


def main(argv: list[str] | None = None, out: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--student", default="STU_003")
    parser.add_argument("--pause-s", type=float, default=1.0)
    args = parser.parse_args(argv)
    settings = Settings()
    missing = [
        k
        for k, v in (("GROQ_API_KEY", settings.groq_api_key), ("COHERE_API_KEY", settings.cohere_api_key))
        if v is None
    ]
    if missing:
        out(f"CONFIG ERROR: {', '.join(missing)} not set (backend/.env)")
        return 2

    from app.api.deps import build_conversation_service
    from app.database.session import build_engine, build_session_factory
    from app.services.session_service import create_live_session

    engine = build_engine(settings)
    factory = build_session_factory(engine)
    service = build_conversation_service(settings)
    records: list[dict[str, Any]] = []

    def ask(session_id: str, question: str, mode: str, label: str) -> dict[str, Any]:
        req = PostMessageRequest(
            student_id=args.student,
            content=question,
            mode=mode,
            client_message_id=uuid.uuid4().hex,  # type: ignore[arg-type]
        )
        with factory() as db:
            rec = _turn_record(label, question, service.post_message(db, session_id, req))
        records.append(rec)
        _print_turn(out, rec)
        time.sleep(args.pause_s)
        return rec

    try:
        with factory() as db:
            chain_session = create_live_session(db, args.student, "M6 demo: rocket chain").session_id
        out(
            f"rocket chain in session {chain_session} (generation {settings.groq_generation_model}, "
            f"embedding {settings.cohere_embedding_model})"
        )
        chain = [ask(chain_session, q, "learn", f"chain {i + 1}") for i, q in enumerate(CHAIN)]

        mode_records = {}
        for mode in ("learn", "challenge", "research"):
            with factory() as db:
                sid = create_live_session(db, args.student, f"M6 demo: {mode} mode").session_id
            mode_records[mode] = ask(sid, MODE_QUESTION, mode, f"mode {mode}")
    finally:
        engine.dispose()

    def has(rec: dict[str, Any], category: str) -> bool:
        return any(e["category"] == category for e in rec["evidence"])

    vacuum_words = ("vacuum", "space", "no air", "without air", "thrust")
    checks = {
        "all chain turns answered": all(r["status"] == "answered" for r in chain),
        "turns 2-4 used history": all(r["history_turns"] > 0 for r in chain[1:]),
        "turns 2-4 had a rewritten or self-contained query (not fallback)": all(
            (r["rewrite"] or {}).get("method") in ("rewritten", "self_contained") for r in chain[1:]
        ),
        "turn 3 retrieval query is about vacuum/thrust": any(
            w in chain[2]["retrieval_query"].lower() for w in vacuum_words
        ),
        "turn 3 evidence includes NASA or ISRO": has(chain[2], "supplementary_nasa")
        or has(chain[2], "supplementary_isro"),
        "turn 4 evidence includes ISRO": has(chain[3], "supplementary_isro"),
        "turn 4 cites ISRO evidence": any(
            e["cited"] and e["category"] == "supplementary_isro" for e in chain[3]["evidence"]
        ),
        "challenge waits for the student's attempt": mode_records["challenge"]["awaiting_student_attempt"]
        is True,
        "learn and research do not wait": not mode_records["learn"]["awaiting_student_attempt"]
        and not mode_records["research"]["awaiting_student_attempt"],
    }
    out("\nchecks:")
    for name, ok in checks.items():
        out(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"m6_chat_demo_{stamp}.json"
    path.write_text(
        json.dumps(
            {
                "generated_at": stamp,
                "model": settings.groq_generation_model,
                "embedding_model": settings.cohere_embedding_model,
                "student": args.student,
                "checks": checks,
                "turns": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    out(f"report: evaluation/results/{path.name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
