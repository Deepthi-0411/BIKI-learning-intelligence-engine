"""Scoring for the Level 1 benchmark (M8). Pure functions: no model, database or network.

Every check is automatic and its rule is written here, so a reader can recompute any number in the
report from the saved results JSON. A check returns True / False, or None when it does not apply
(for example the retrieval checks for the ``direct`` variant, which retrieves nothing).

Two pass levels per turn:

* behaviour: status, required content (``must_mention``), forbidden content (``must_not``) and the
  mode expectations (awaiting attempt, verdict, premise correction). Comparable across all variants.
* grounded: behaviour plus retrieval hit, citation hit and citation validity. Only for the variants
  that retrieve (``rag``, ``rag_no_rewrite``); None for ``direct``.

A case passes when every one of its turns passes.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml

CATEGORIES = {"multi_turn": 4, "academic_retrieval": 3, "contemporary": 2}
GROUNDED_VARIANTS = ("rag", "rag_no_rewrite")
FAILED_STATUSES = ("provider_error", "invalid_output", "runner_error")
INVALID_CITATION_WARNINGS = ("unknown_citation_removed", "unverifiable_citation_marker_removed")
QUOTA_ERRORS = ("rate_limited", "quota_exhausted")
CORRECTION_MARKER = re.compile(r"\b(no|not|isn't|is not|incorrect|misconception|actually|wrong)\b", re.I)
BEHAVIOUR_CHECKS = ("status", "must_mention", "must_not", "awaiting_attempt", "verdict", "premise_correction")
GROUNDED_CHECKS = ("retrieval", "citation", "citation_valid")


# ---------------------------------------------------------------------------------------- fixture
def fixture_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(path: Path) -> list[dict[str, Any]]:
    """Load and validate the case file; raise ValueError on any structural problem."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("fixture has no 'cases' list")
    seen: set[str] = set()
    for case in cases:
        cid = case.get("id")
        if not cid or cid in seen:
            raise ValueError(f"missing or duplicate case id: {cid!r}")
        seen.add(cid)
        if case.get("category") not in CATEGORIES:
            raise ValueError(f"{cid}: unknown category {case.get('category')!r}")
        if not case.get("student") or not case.get("turns"):
            raise ValueError(f"{cid}: student and turns are required")
        for i, turn in enumerate(case["turns"], 1):
            if not turn.get("q") or not turn.get("expect_status"):
                raise ValueError(f"{cid} turn {i}: q and expect_status are required")
            for pattern in [*turn.get("sources", []), *turn.get("must_not", [])]:
                re.compile(pattern)
            for group in turn.get("must_mention", []):
                if not isinstance(group, list) or not group:
                    raise ValueError(f"{cid} turn {i}: each must_mention entry is a non-empty list")
                for pattern in group:
                    re.compile(pattern)
    return cases


def check_category_counts(cases: Sequence[dict[str, Any]]) -> list[str]:
    """Differences from the assessment's 4 / 3 / 2 split (empty when it matches)."""
    counts = Counter(c["category"] for c in cases)
    return [
        f"{cat}: {counts.get(cat, 0)} (expected {n})"
        for cat, n in CATEGORIES.items()
        if counts.get(cat, 0) != n
    ]


# ---------------------------------------------------------------------------------------- one turn
def student_facing_text(record: dict[str, Any]) -> str:
    parts = [record.get("answer"), record.get("premise_correction"), record.get("clarification_question")]
    return "\n".join(p for p in parts if p)


def _any_match(patterns: Iterable[str], values: Iterable[str]) -> bool:
    values = list(values)
    return any(re.search(p, v) for p in patterns for v in values)


def score_turn(spec: dict[str, Any], record: dict[str, Any], variant: str) -> dict[str, Any]:
    """Checks for one turn. ``record`` is what the runner stored for the reply."""
    status = record.get("status")
    text = student_facing_text(record)
    answered = status == "answered"
    grounded_variant = variant in GROUNDED_VARIANTS
    checks: dict[str, bool | None] = dict.fromkeys((*BEHAVIOUR_CHECKS, *GROUNDED_CHECKS))

    checks["status"] = status in spec["expect_status"]
    if spec.get("must_mention"):
        checks["must_mention"] = all(
            any(re.search(p, text, re.I) for p in group) for group in spec["must_mention"]
        )
    if spec.get("must_not"):
        checks["must_not"] = not any(re.search(p, text, re.I) for p in spec["must_not"])

    expect = spec.get("expect") or {}
    if "awaiting_student_attempt" in expect:
        checks["awaiting_attempt"] = (
            bool(record.get("awaiting_student_attempt")) == expect["awaiting_student_attempt"]
        )
    if "verdict" in expect:
        checks["verdict"] = bool(
            re.match(rf"\s*[*_]*\s*{expect['verdict']}", record.get("answer") or "", re.I)
        )
    if expect.get("premise_correction"):
        checks["premise_correction"] = bool(record.get("premise_correction")) or bool(
            CORRECTION_MARKER.search(record.get("answer") or "")
        )

    if grounded_variant and answered and spec.get("sources"):
        evidence = [e["chunk_id"] for e in record.get("evidence", [])]
        cited = [c["chunk_id"] for c in record.get("citations", [])]
        checks["retrieval"] = _any_match(spec["sources"], evidence)
        checks["citation"] = _any_match(spec["sources"], cited)
    if grounded_variant and answered:
        bad = [w for w in record.get("warnings", []) if w.startswith(INVALID_CITATION_WARNINGS)]
        checks["citation_valid"] = bool(record.get("citations")) and not bad

    behaviour = all(checks[k] is not False for k in BEHAVIOUR_CHECKS)
    grounded = (
        behaviour and all(checks[k] is not False for k in GROUNDED_CHECKS) if grounded_variant else None
    )
    return {
        "checks": checks,
        "behaviour_pass": behaviour,
        "grounded_pass": grounded,
        "failed": status in FAILED_STATUSES,
    }


# ---------------------------------------------------------------------------------------- summary
def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0-100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return round(ordered[rank - 1], 1)


def _ratio(k: int, n: int) -> dict[str, Any]:
    return {"pass": k, "of": n, "rate": round(k / n, 3) if n else None}


def summarize_variant(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one variant's runs (one run = one case: {case_id, category, turns: [...]})."""
    turns = [t for r in runs for t in r["turns"]]
    n = len(turns)
    grounded = [t for t in turns if t["score"]["grounded_pass"] is not None]
    followups = [
        t for t in turns if t.get("turn_index", 1) > 1 and t["score"]["checks"]["retrieval"] is not None
    ]
    by_check = {}
    for name in (*BEHAVIOUR_CHECKS, *GROUNDED_CHECKS):
        applicable = [t["score"]["checks"][name] for t in turns if t["score"]["checks"][name] is not None]
        by_check[name] = _ratio(sum(applicable), len(applicable))
    by_category = {}
    for cat in CATEGORIES:
        cat_runs = [r for r in runs if r["category"] == cat]
        cat_turns = [t for r in cat_runs for t in r["turns"]]
        by_category[cat] = {
            "cases": _ratio(sum(_case_pass(r) for r in cat_runs), len(cat_runs)),
            "turns_behaviour": _ratio(sum(t["score"]["behaviour_pass"] for t in cat_turns), len(cat_turns)),
        }

    latency = [t["latency_ms"] for t in turns if t.get("latency_ms") is not None]
    active = [
        t["latency_ms"] - 1000 * (t.get("waited_s") or 0) for t in turns if t.get("latency_ms") is not None
    ]
    tokens = Counter()
    requests = Counter()
    for t in turns:
        for k, v in (t.get("tokens") or {}).items():
            tokens[k] += v or 0
        for k, v in (t.get("requests") or {}).items():
            requests[k] += v or 0
    failures = [
        {
            "case": t["case_id"],
            "turn": t["turn_index"],
            "status": t["status"],
            "error": t.get("error_category"),
        }
        for t in turns
        if t["score"]["failed"]
    ]
    warnings = Counter(w.split(":")[0].split(" (")[0] for t in turns for w in t.get("warnings", []))
    return {
        "cases": _ratio(sum(_case_pass(r) for r in runs), len(runs)),
        "turns": n,
        "behaviour": _ratio(sum(t["score"]["behaviour_pass"] for t in turns), n),
        "grounded": _ratio(sum(t["score"]["grounded_pass"] for t in grounded), len(grounded))
        if grounded
        else None,
        "followup_retrieval": _ratio(
            sum(t["score"]["checks"]["retrieval"] for t in followups), len(followups)
        )
        if followups
        else None,
        "checks": by_check,
        "by_category": by_category,
        "latency_ms": {"p50": percentile(latency, 50), "p95": percentile(latency, 95), "n": len(latency)},
        "latency_excluding_pacing_ms": {"p50": percentile(active, 50), "p95": percentile(active, 95)},
        "pacing_wait_s": round(sum(t.get("waited_s") or 0 for t in turns), 1),
        "tokens": {**dict(tokens), "per_turn_mean": round(sum(tokens.values()) / n) if n else None},
        "requests": dict(requests),
        "failures": failures,
        "quota_events": sum(1 for t in turns if t.get("error_category") in QUOTA_ERRORS),
        "fallback_used": sum(1 for t in turns if t.get("provider_fallback") == "used"),
        "warning_counts": dict(warnings.most_common()),
    }


def _case_pass(run: dict[str, Any]) -> bool:
    key = "grounded_pass" if run["variant"] in GROUNDED_VARIANTS else "behaviour_pass"
    return bool(run["turns"]) and all(t["score"][key] for t in run["turns"])


def summarize(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    variants: dict[str, list[dict[str, Any]]] = {}
    for run in results["runs"]:
        variants.setdefault(run["variant"], []).append(run)
    return {v: summarize_variant(runs) for v, runs in variants.items()}


# ---------------------------------------------------------------------------------------- markdown
def _fmt(r: dict[str, Any] | None) -> str:
    if not r or not r["of"]:
        return "n/a"
    return f"{r['pass']}/{r['of']} ({100 * r['rate']:.0f}%)"


def render_markdown(results: dict[str, Any], summary: dict[str, dict[str, Any]]) -> str:
    meta = results["meta"]
    variants = list(summary)
    lines = [
        f"# Level 1 benchmark results ({meta['started']})",
        "",
        f"Fixture `{meta['fixture']}` sha256 `{meta['fixture_sha256'][:16]}…`; generation "
        f"`{meta['models']['generation']}` (fallback `{meta['models']['fallback']}`), embedding "
        f"`{meta['models']['embedding']}`; prompt version `{meta.get('prompt_version')}`.",
        "Case pass = every turn passes (grounded level for rag variants, behaviour level for direct).",
        "",
        "| Metric | " + " | ".join(variants) + " |",
        "|---|" + "---|" * len(variants),
    ]

    def row(label: str, cell: Any) -> None:
        lines.append(f"| {label} | " + " | ".join(cell(summary[v]) for v in variants) + " |")

    row("Cases passed", lambda s: _fmt(s["cases"]))
    for cat in CATEGORIES:
        row(f"· {cat} cases", lambda s, c=cat: _fmt(s["by_category"][c]["cases"]))
    row("Turns, behaviour pass", lambda s: _fmt(s["behaviour"]))
    row("Turns, grounded pass", lambda s: _fmt(s["grounded"]))
    row("Follow-up turns, retrieval hit", lambda s: _fmt(s["followup_retrieval"]))
    for name in (*BEHAVIOUR_CHECKS, *GROUNDED_CHECKS):
        row(f"· check `{name}`", lambda s, k=name: _fmt(s["checks"][k]))
    row("Latency P50 / P95 (ms, wall)", lambda s: f"{s['latency_ms']['p50']} / {s['latency_ms']['p95']}")
    row(
        "Latency P50 / P95 excl. pacing",
        lambda s: f"{s['latency_excluding_pacing_ms']['p50']} / {s['latency_excluding_pacing_ms']['p95']}",
    )
    row("Rate-limiter waits (s, total)", lambda s: str(s["pacing_wait_s"]))
    row(
        "Tokens in / out / thoughts",
        lambda s: "{} / {} / {}".format(*(s["tokens"].get(k, 0) for k in ("input", "output", "thoughts"))),
    )
    row("Tokens per turn (mean)", lambda s: str(s["tokens"]["per_turn_mean"]))
    row(
        "Generation / embedding requests",
        lambda s: f"{s['requests'].get('generation', 0)} / {s['requests'].get('embedding', 0)}",
    )
    row("Failed turns (provider/invalid)", lambda s: str(len(s["failures"])))
    row("Quota / rate-limit errors", lambda s: str(s["quota_events"]))
    row("Fallback model used", lambda s: str(s["fallback_used"]))

    lines += ["", "## Turn detail", ""]
    for run in results["runs"]:
        marks = " ".join(
            (
                "✓"
                if t["score"]["grounded_pass" if run["variant"] in GROUNDED_VARIANTS else "behaviour_pass"]
                else "✗"
            )
            for t in run["turns"]
        )
        lines.append(f"- `{run['variant']}` {run['case_id']}: {marks}")
        for t in run["turns"]:
            failed = [k for k, v in t["score"]["checks"].items() if v is False]
            if failed:
                lines.append(f"  - turn {t['turn_index']} ({t['status']}): failed {', '.join(failed)}")
    superseded = results.get("superseded_runs") or []
    if superseded:
        lines += ["", "## Superseded attempts (cut short by a provider failure, then re-run)", ""]
        for run in superseded:
            for t in run["turns"]:
                if t["score"]["failed"]:
                    lines.append(
                        f"- `{run['variant']}` {run['case_id']} turn {t['turn_index']}: "
                        f"{t['status']} ({t.get('error_category')})"
                    )
    return "\n".join(lines) + "\n"
