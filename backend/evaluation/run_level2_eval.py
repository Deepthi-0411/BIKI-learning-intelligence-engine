"""Level 2 checks: benchmark cases and agreement with my expected outcomes for the dataset.

    cd backend
    uv run python -m evaluation.run_level2_eval --cases            # 6 cases (2 make live model calls)
    uv run python -m evaluation.run_level2_eval --cases --offline  # only the 4 deterministic cases
    uv run python -m evaluation.run_level2_eval --dataset          # stored evaluations vs expected (no calls)

``--cases`` runs ``evaluation/level2_cases.yaml``:

* ``evaluation`` cases call the real evaluator (retrieval + one Gemini call + server checks) on a
  question/answer pair that is not in the dataset, and check the verdict, the misconception code and
  that a negative verdict quotes the answer;
* ``misconception`` and ``recommendation`` cases replay judged answers through the rules in
  ``app/learning/tracker.py`` and check the status trail and the recommended activity.

``--dataset`` compares the evaluations stored by ``scripts.process_learning_history`` (current
evaluator version) with ``evaluation/fixtures/level2_dataset_expected.yaml``. Those expectations
are my own judgement, not labels: the result is reported as agreement, never as accuracy.

Results go to ``evaluation/results/level2_<what>_<UTC>.json`` with a markdown summary printed.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from app.core.config import BACKEND_DIR, get_settings
from app.core.logging import configure_logging
from app.database.session import build_engine, build_session_factory
from app.learning.service import LearningService
from app.learning.taxonomy import Taxonomy, load_taxonomy
from app.learning.tracker import Fact, replay
from app.models import AssessmentInteraction
from app.models.learning import AnswerEvaluation

EVAL_DIR = BACKEND_DIR / "evaluation"
CASES = EVAL_DIR / "level2_cases.yaml"
EXPECTED = EVAL_DIR / "fixtures" / "level2_dataset_expected.yaml"
RESULTS = EVAL_DIR / "results"
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _facts(rows: list[list[str]]) -> list[Fact]:
    facts = []
    for n, row in enumerate(rows):
        label, concept, verdict, reasoning, error, code, *rest = row
        facts.append(
            Fact(
                evaluation_id=f"case-{n}",
                occurred_at=T0 + timedelta(minutes=n),
                turn_label=label,
                concept_id=concept,
                verdict=verdict,
                reasoning=reasoning,
                error_type=error,
                misconception_code=None if code == "none" else code,
                confidence=rest[0] if rest else None,
            )
        )
    return facts


def run_misconception(case: dict[str, Any], taxonomy: Taxonomy) -> dict[str, Any]:
    r = replay(_facts(case["answers"]), taxonomy)
    code = case["expect"]["code"]
    trail = [c.status for c in r.misconceptions if c.code == code]
    return {
        "observed": {"trail": trail, "rules": [c.rule for c in r.misconceptions if c.code == code]},
        "passed": trail == case["expect"]["trail"],
    }


def run_recommendation(case: dict[str, Any], taxonomy: Taxonomy) -> dict[str, Any]:
    r = replay(_facts(case["answers"]), taxonomy)
    latest = [x for x in r.recommendations if x.topic == case["topic"]][-1]
    exp = case["expect"]
    return {
        "observed": {
            "activity": latest.activity,
            "concept_id": latest.concept_id,
            "rule": latest.rule,
            "rationale": latest.rationale,
        },
        "passed": latest.activity == exp["activity"] and latest.concept_id == exp["concept_id"],
    }


def run_evaluation(case: dict[str, Any], service: LearningService, db: Any) -> dict[str, Any]:
    from app.learning.evaluator import AnswerInput, EvaluationFailed

    assert service.evaluator is not None
    item = AnswerInput(
        student_id="L2_CASE",
        session_id="L2_CASE",
        source="live",
        occurred_at=datetime.now(UTC),
        question=case["question"],
        answer=case["answer"],
        message_id=uuid.uuid4(),
    )
    try:
        run = service.evaluator.evaluate(db, item)
    except EvaluationFailed as exc:
        return {"observed": {"error": exc.kind, "message": str(exc)}, "passed": False, "failed": exc.kind}
    c = run.checked
    exp = case["expect"]
    quoted = bool(c.incorrect_points) or c.verdict == "correct"
    checks = {
        "verdict": c.verdict in exp["verdict"],
        "misconception_code": (c.misconception_code or "none") in exp["misconception_code"],
        "quote": quoted or not exp.get("needs_quote"),
    }
    return {
        "observed": {
            "verdict": c.verdict,
            "reasoning": c.reasoning,
            "error_type": c.error_type,
            "misconception_code": c.misconception_code,
            "concept_id": c.concept_id,
            "incorrect_points": [p.model_dump() for p in c.incorrect_points],
            "evidence": [e.get("chunk_id") for e in c.evidence],
            "follow_up_question": c.follow_up_question,
            "warnings": c.warnings,
            "model": run.diagnostics.get("model"),
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def cases(offline: bool) -> dict[str, Any]:
    taxonomy = load_taxonomy()
    spec = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    settings = get_settings()
    live = not offline and settings.gemini_key_configured
    results: list[dict[str, Any]] = []
    service = db = None
    if live:
        from app.api.deps import build_conversation_service
        from app.learning.evaluator import AnswerEvaluator

        tutor = build_conversation_service(settings).tutor
        service = LearningService(taxonomy, AnswerEvaluator(settings, tutor, taxonomy))
        db = build_session_factory(build_engine(settings))()
    try:
        for case in spec["cases"]:
            kind = case["kind"]
            if kind == "misconception":
                out = run_misconception(case, taxonomy)
            elif kind == "recommendation":
                out = run_recommendation(case, taxonomy)
            elif live:
                out = run_evaluation(case, service, db)
            else:
                out = {"skipped": "offline or GEMINI_API_KEY not set", "passed": None}
            results.append({"id": case["id"], "kind": kind, "why": case["why"], **out})
    finally:
        if db is not None:
            db.rollback()  # evaluation cases store nothing
            db.close()
    return {"what": "cases", "results": results}


def dataset() -> dict[str, Any]:
    taxonomy = load_taxonomy()
    expected = yaml.safe_load(EXPECTED.read_text(encoding="utf-8"))["answers"]
    version = LearningService(taxonomy).version
    settings = get_settings()
    rows: list[dict[str, Any]] = []
    with build_session_factory(build_engine(settings))() as db:
        stmt = (
            select(AnswerEvaluation, AssessmentInteraction)
            .join(
                AssessmentInteraction,
                (AssessmentInteraction.session_id == AnswerEvaluation.session_id)
                & (AssessmentInteraction.turn_id == AnswerEvaluation.turn_id),
            )
            .where(AnswerEvaluation.source == "imported", AnswerEvaluation.evaluator_version == version)
            .order_by(AnswerEvaluation.student_id, AnswerEvaluation.occurred_at)
        )
        for ev, ia in db.execute(stmt):
            key = f"S{ia.session_id.rsplit('_S', 1)[1]} t{ia.turn_id}"
            exp = expected.get(ev.student_id, {}).get(key)
            if exp is None:
                continue
            verdict, reasoning, _error, code = exp
            rows.append(
                {
                    "student": ev.student_id,
                    "turn": key,
                    "expected": {"verdict": verdict, "reasoning": reasoning, "code": code},
                    "observed": {
                        "verdict": ev.verdict,
                        "reasoning": ev.reasoning,
                        "code": ev.misconception_code or "none",
                    },
                    "answer": ia.student_response,
                }
            )
    total = sum(len(v) for v in expected.values())

    def agree(field: str) -> int:
        return sum(r["expected"][field] == r["observed"][field] for r in rows)

    confusion = Counter((r["expected"]["verdict"], r["observed"]["verdict"]) for r in rows)
    return {
        "what": "dataset",
        "evaluator_version": version,
        "expected_answers": total,
        "compared": len(rows),
        "agreement": {f: agree(f) for f in ("verdict", "reasoning", "code")},
        "confusion": [{"expected": e, "observed": o, "n": n} for (e, o), n in sorted(confusion.items())],
        "disagreements": [
            r
            for r in rows
            if r["expected"]["verdict"] != r["observed"]["verdict"]
            or r["expected"]["code"] != r["observed"]["code"]
        ],
    }


def markdown(report: dict[str, Any]) -> str:
    if report["what"] == "cases":
        lines = ["| Case | Kind | Result | Observed |", "|---|---|---|---|"]
        for r in report["results"]:
            status = {True: "pass", False: "FAIL", None: "skipped"}[r["passed"]]
            obs = r.get("observed", {})
            short = ", ".join(
                f"{k}={v}"
                for k, v in obs.items()
                if k in ("verdict", "misconception_code", "trail", "activity", "concept_id", "error")
            )
            lines.append(f"| {r['id']} | {r['kind']} | {status} | {short} |")
        return "\n".join(lines)
    n = report["compared"]
    a = report["agreement"]
    lines = [
        f"Evaluator {report['evaluator_version']}: {n} of {report['expected_answers']} answers compared.",
        "",
        "| Field | Agreement with my expected outcomes |",
        "|---|---|",
        *(f"| {k} | {v}/{n} |" for k, v in a.items()),
        "",
        "| Expected verdict | Evaluator verdict | n |",
        "|---|---|---|",
        *(f"| {c['expected']} | {c['observed']} | {c['n']} |" for c in report["confusion"]),
    ]
    if report["disagreements"]:
        lines += ["", "Disagreements:"]
        lines += [
            f"- {d['student']} {d['turn']}: expected {d['expected']['verdict']}/{d['expected']['code']}, "
            f"evaluator {d['observed']['verdict']}/{d['observed']['code']}"
            for d in report["disagreements"]
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cases", action="store_true", help="Run evaluation/level2_cases.yaml")
    parser.add_argument("--offline", action="store_true", help="With --cases: skip the live evaluation cases")
    parser.add_argument("--dataset", action="store_true", help="Compare stored evaluations with expectations")
    args = parser.parse_args(argv)
    if not (args.cases or args.dataset):
        parser.error("choose --cases and/or --dataset")
    configure_logging("WARNING")
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    failed = False
    for what, fn in (("cases", lambda: cases(args.offline)), ("dataset", dataset)):
        if not getattr(args, what):
            continue
        report = fn()
        path = RESULTS / f"level2_{what}_{stamp}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(markdown(report))
        print(f"\nwritten {Path(path).relative_to(BACKEND_DIR)}\n")
        if what == "cases":
            failed |= any(r["passed"] is False for r in report["results"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
