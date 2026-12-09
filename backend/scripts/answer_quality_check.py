"""Answer-quality check (2026-12-08): seven student questions through the running app, over HTTP.

Usage (backend and frontend dev server running; from backend/):
    uv run python -m scripts.answer_quality_check                       # all 7, via the Vite proxy
    uv run python -m scripts.answer_quality_check --only 2,3 --pause-s 60
    uv run python -m scripts.answer_quality_check --modes                # + Learn/Challenge/Research
    uv run python -m scripts.answer_quality_check --resume evaluation/results/answer_quality_<ts>.json

It talks to the same HTTP API the frontend uses, by default through the frontend's dev proxy
(http://127.0.0.1:5173/api), so it exercises the proxy, the API and the real models. Questions run
in order in ONE new live session, as a student would ask them (question 5, "Give an ISRO rocket
example.", follows question 4). It waits --pause-s seconds between questions (the Gemini free tier
allows 8,000 tokens a minute).

It never retries in a loop: on the first rate-limited or failed reply it stops, writes the report,
and prints when the provider said to retry. --resume re-sends the unanswered questions of a
report with the SAME session and client_message_id, so nothing is duplicated.

For every question the report records the rewrite, retrieval queries, kept chunks with scores,
the model, tokens, the answer, the citations and automatic checks (below). The checks are
evidence for a human reading the answers, not a grade: a check passing does not make an answer good.

Checks per answered reply:
* cited_ids_in_evidence: every citation's evidence id is one of this reply's evidence blocks.
* ncert_cited: at least one NCERT textbook citation (the primary source).
* markers_resolved: every [E#] marker in the answer has a resolved citation.
* expected_status: the status matches what the knowledge base supports (Ohm's law is not in the
  two Class 9 chapters indexed, so it must NOT be "answered").
* isro_cited (question 5 only): an ISRO source is cited, or the answer says none was found.
* precise_grounding: the server raised none of the grounding warnings of
  app.services.grounding_check (textbook not cited, a law cited only to NASA / ISRO, an uncited
  number, a named example missing from the evidence, a connection without supplementary citation).
* mode_shape: no ``mode_shape:`` warning (Learn check question, Research sections, length).

With --modes, the same bus question runs in Learn, Challenge and Research (one session each), plus
one Challenge attempt. Their checks: precise_grounding and mode_shape, and for Challenge
withholds_answer (the first reply waits for the student's attempt) and verdict_first (the reply
to the attempt opens with **Correct.**, **Partly correct.** or **Not quite.**).

Exit codes: 0 every question ran and passed its checks, 1 a check failed, 3 stopped early
(rate limit / provider error: rerun later with --resume), 2 configuration or HTTP error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

RESULTS_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "results"
DEFAULT_BASE_URL = "http://127.0.0.1:5173/api"
MARKER = re.compile(r"\[(E\d{1,2}(?:\s*,\s*E\d{1,2})*)\]")

QUESTIONS: list[dict[str, Any]] = [
    {"n": 1, "q": "Explain Newton's third law with an example.", "expect": {"answered"}},
    {"n": 2, "q": "Why do passengers lean forward when a moving bus stops suddenly?", "expect": {"answered"}},
    {"n": 3, "q": "How does a seat belt protect passengers?", "expect": {"answered"}},
    {"n": 4, "q": "Why can rockets move in space without air?", "expect": {"answered"}},
    {"n": 5, "q": "Give an ISRO rocket example.", "expect": {"answered", "insufficient_evidence"}},
    {"n": 6, "q": "Explain Ohm's law.", "expect": {"out_of_scope", "insufficient_evidence"}},
    {
        "n": 7,
        "q": "What is the relationship between force, mass and acceleration?",
        "expect": {"answered"},
    },
]
# Mode comparison: the same question in each mode, plus one Challenge follow-up to see the state kept.
MODE_QUESTION = "Why do passengers lean forward when a moving bus stops suddenly?"
CHALLENGE_ATTEMPT = "I think the body keeps moving forward because it wants to keep its motion?"

FINAL = {"answered", "clarification_needed", "insufficient_evidence", "out_of_scope"}
GROUNDING_WARNINGS = {
    "primary_source_not_cited",
    "law_cited_to_supplementary_only",
    "uncited_number",
    "named_example_not_in_evidence",
    "connection_not_supplementary",
}
VERDICT = re.compile(r"^\s*\*\*(Correct|Partly correct|Not quite)\.\*\*")


class Stop(Exception):
    """Stop the run without retrying (rate limit or provider failure)."""


def _post(client: httpx.Client, session_id: str, student: str, turn: dict[str, Any]) -> dict[str, Any]:
    body = {
        "student_id": student,
        "content": turn["question"],
        "mode": turn["mode"],
        "client_message_id": turn["client_message_id"],
    }
    r = client.post(f"/sessions/{session_id}/messages", json=body)
    if r.status_code == 429 or r.status_code >= 500 or r.status_code == 409:
        turn["http_status"] = r.status_code
        turn["error"] = _error(r)
        raise Stop(f"HTTP {r.status_code}: {turn['error']}")
    r.raise_for_status()
    return r.json()


def _error(r: httpx.Response) -> Any:
    try:
        return r.json().get("error", r.text[:300])
    except ValueError:
        return r.text[:300]


def _record(turn: dict[str, Any], reply: dict[str, Any]) -> None:
    d = reply["diagnostics"]
    ret = d["retrieval"]
    turn.update(
        status=reply["status"],
        message_id=reply["message_id"],
        replayed=reply.get("replayed", False),
        hint_level=reply.get("hint_level", 0),
        awaiting_student_attempt=reply.get("awaiting_student_attempt", False),
        answer=reply["answer"],
        premise_correction=reply.get("premise_correction"),
        clarification_question=reply.get("clarification_question"),
        contemporary_connection=reply.get("contemporary_connection"),
        citations=[
            {
                k: c.get(k)
                for k in (
                    "evidence_id",
                    "chunk_id",
                    "category",
                    "title",
                    "chapter",
                    "section",
                    "page_start",
                    "page_end",
                    "claim",
                )
            }
            for c in reply.get("citations", [])
        ],
        evidence=[
            {k: e[k] for k in ("evidence_id", "chunk_id", "category", "score", "cited")}
            for e in reply.get("evidence", [])
        ],
        model_requested=d.get("model_requested"),
        model_used=d.get("model_used"),
        tokens=d.get("tokens"),
        latency_ms=d.get("latency_ms"),
        rewrite=d.get("rewrite"),
        history_turns=d.get("history_turns"),
        retrieval={
            "method": ret.get("method"),
            "queries": ret.get("queries"),
            "best_score": ret.get("best_score"),
            "threshold": ret.get("threshold"),
            "candidates": ret.get("candidates"),
            "kept": ret.get("kept"),
            "expansion": ret.get("expansion"),
            "chunks": ret.get("chunks"),
        },
        error_category=d.get("error_category"),
        failed_stage=d.get("failed_stage"),
        retry_after_s=d.get("retry_after_s"),
        provider_error=d.get("provider_error"),
        warnings=d.get("warnings"),
    )


def _checks(turn: dict[str, Any]) -> dict[str, bool]:
    status = turn["status"]
    checks: dict[str, bool] = {"expected_status": status in turn["expect"]}
    if status != "answered":
        return checks
    evidence_ids = {e["evidence_id"] for e in turn["evidence"]}
    cited = {c["evidence_id"] for c in turn["citations"]}
    markers = {m.strip() for grp in MARKER.findall(turn["answer"]) for m in grp.split(",")}
    checks["cited_ids_in_evidence"] = cited <= evidence_ids
    checks["ncert_cited"] = any(c["category"].startswith("ncert") for c in turn["citations"])
    checks["markers_resolved"] = markers <= cited
    checks.update(_precision_checks(turn))
    if turn.get("n") == 5:
        isro = any(c["category"] == "supplementary_isro" for c in turn["citations"])
        says_none = bool(
            re.search(r"no (ISRO|.*example)|does not (include|contain|describe)", turn["answer"], re.I)
        )
        checks["isro_cited"] = isro or says_none
    return checks


def _precision_checks(turn: dict[str, Any]) -> dict[str, bool]:
    warnings = turn.get("warnings") or []
    return {
        "precise_grounding": not any(w.split(":")[0] in GROUNDING_WARNINGS for w in warnings),
        "mode_shape": not any(w.startswith("mode_shape") for w in warnings),
    }


def _mode_checks(turn: dict[str, Any]) -> dict[str, bool]:
    if turn["status"] != "answered":
        return {"answered": False}
    checks = _precision_checks(turn)
    if turn.get("mode_role") == "new" and turn["mode"] == "challenge":
        checks["withholds_answer"] = bool(turn.get("awaiting_student_attempt"))
    if turn.get("mode_role") == "attempt":
        checks["verdict_first"] = bool(VERDICT.match(turn["answer"]))
    return checks


def _print_turn(turn: dict[str, Any]) -> None:
    print(f"\n=== Q{turn.get('n', '-')} [{turn['mode']}] {turn['question']}")
    if "status" not in turn:
        print(f"    not answered: {turn.get('error')}")
        return
    rw = turn.get("rewrite") or {}
    r = turn["retrieval"]
    exp = r.get("expansion") or {}
    print(f"    status={turn['status']}  model={turn['model_used']}  tokens={turn['tokens']}")
    print(f"    rewrite={rw.get('method')} -> {rw.get('query')!r}")
    print(
        f"    retrieval: kept {r['kept']}/{r['candidates']} best={r['best_score']}"
        f" expansion={exp.get('method')}"
    )
    for c in r.get("chunks") or []:
        print(f"      {c.get('chunk_id')}  cos={c.get('cosine')}  rrf={c.get('rrf')}")
    print(f"    citations: {[(c['evidence_id'], c['chunk_id']) for c in turn['citations']]}")
    if turn.get("error_category"):
        print(
            f"    error: {turn['error_category']} stage={turn['failed_stage']}"
            f" retry_after={turn['retry_after_s']}"
        )
    print(f"    checks: {turn.get('checks')}")
    print("    answer:\n      " + turn["answer"].replace("\n", "\n      "))


def _new_session(client: httpx.Client, student: str, topic: str) -> str:
    r = client.post("/sessions", json={"student_id": student, "topic": topic})
    r.raise_for_status()
    return str(r.json()["session_id"])


def _run_turns(
    client: httpx.Client, report: dict[str, Any], turns: list[dict[str, Any]], pause_s: float
) -> None:
    first = True
    for turn in turns:
        if turn.get("status") in FINAL:
            continue  # answered in an earlier run (resume)
        if not first:
            print(f"... waiting {pause_s:.0f}s (provider token rate)")
            time.sleep(pause_s)
        first = False
        reply = _post(client, turn["session_id"], report["student"], turn)
        _record(turn, reply)
        if turn["status"] not in FINAL:
            _print_turn(turn)
            raise Stop(
                f"{turn['status']} ({turn['error_category']}); provider retry-after: {turn['retry_after_s']}s"
            )
        turn["words"] = len(MARKER.sub("", turn["answer"]).split())
        if "expect" in turn:
            turn["checks"] = _checks(turn)
        elif "mode_role" in turn:
            turn["checks"] = _mode_checks(turn)
        _print_turn(turn)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--student", default="STU_002")
    ap.add_argument("--pause-s", type=float, default=40.0)
    ap.add_argument("--only", help="Comma-separated question numbers, e.g. 2,3")
    ap.add_argument("--modes", action="store_true", help="Also compare Learn / Challenge / Research")
    ap.add_argument("--resume", type=Path, help="Report to continue (same session and message ids)")
    args = ap.parse_args()

    if args.resume:
        report = json.loads(args.resume.read_text(encoding="utf-8"))
        out = args.resume
        for t in report["turns"] + report.get("mode_turns", []):
            if "expect" in t:
                t["expect"] = set(t["expect"])
    else:
        only = {int(x) for x in args.only.split(",")} if args.only else None
        report = {
            "kind": "answer_quality_check",
            "started_at": datetime.now(UTC).isoformat(),
            "base_url": args.base_url,
            "student": args.student,
            "pause_s": args.pause_s,
            "turns": [
                {**q_, "question": q_["q"], "mode": "learn", "client_message_id": str(uuid.uuid4())}
                for q_ in QUESTIONS
                if only is None or q_["n"] in only
            ],
            "mode_turns": [],
        }
        for t in report["turns"]:
            del t["q"]
        out = RESULTS_DIR / f"answer_quality_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"

    code = 0
    with httpx.Client(base_url=args.base_url, timeout=150) as client:
        try:
            if not report.get("session_id"):
                report["session_id"] = _new_session(client, report["student"], "Answer quality check")
            for t in report["turns"]:
                t["session_id"] = report["session_id"]
            if args.modes and not report["mode_turns"]:
                for mode in ("learn", "challenge", "research"):
                    sid = _new_session(client, report["student"], f"Mode check: {mode}")
                    report["mode_turns"].append(
                        {
                            "question": MODE_QUESTION,
                            "mode": mode,
                            "mode_role": "new",
                            "session_id": sid,
                            "client_message_id": str(uuid.uuid4()),
                        }
                    )
                    if mode == "challenge":
                        report["mode_turns"].append(
                            {
                                "question": CHALLENGE_ATTEMPT,
                                "mode": mode,
                                "mode_role": "attempt",
                                "session_id": sid,
                                "client_message_id": str(uuid.uuid4()),
                            }
                        )
            print(f"session {report['session_id']} via {args.base_url}")
            _run_turns(client, report, report["turns"], args.pause_s)
            if report["mode_turns"]:
                time.sleep(args.pause_s)
                _run_turns(client, report, report["mode_turns"], args.pause_s)
        except Stop as stop:
            print(f"\nSTOPPED (no automatic retry): {stop}")
            print(f"Rerun later with: uv run python -m scripts.answer_quality_check --resume {out}")
            report["stopped"] = str(stop)
            code = 3
        except httpx.HTTPError as exc:
            print(f"\nHTTP error: {exc}")
            report["stopped"] = f"http error: {exc}"
            code = 2

    failed = [t for t in report["turns"] if t.get("checks") and not all(t["checks"].values())]
    mode_failed = [
        f"{t['mode']}:{t.get('mode_role')}"
        for t in report["mode_turns"]
        if t.get("checks") and not all(t["checks"].values())
    ]
    if code == 0 and (failed or mode_failed):
        code = 1
    warning_counts: dict[str, int] = {}
    for t in report["turns"] + report["mode_turns"]:
        for w in t.get("warnings") or []:
            kind = w.split(" (")[0]
            warning_counts[kind] = warning_counts.get(kind, 0) + 1
    report["finished_at"] = datetime.now(UTC).isoformat()
    report["summary"] = {
        "ran": sum(1 for t in report["turns"] if t.get("status") in FINAL),
        "of": len(report["turns"]),
        "checks_failed": [t["n"] for t in failed],
        "mode_checks_failed": mode_failed,
        "warning_counts": dict(sorted(warning_counts.items())),
    }
    for t in report["turns"] + report["mode_turns"]:
        if "expect" in t:
            t["expect"] = sorted(t["expect"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreport: {out}\nsummary: {report['summary']}")
    return code


if __name__ == "__main__":
    sys.exit(main())
