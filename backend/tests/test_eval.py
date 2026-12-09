"""M8 benchmark: fixture integrity, scoring rules, the direct baseline and the run/report loop.

Mocked: no real model or database. The direct runner goes through the real ``GeminiClient`` over the
scripted SDK fake; the rag runners are replaced by a fake that returns stored-reply records.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from app.schemas.conversation import TutorResponse
from app.services.gemini_provider import GeminiClient
from evaluation import run_eval, scoring
from tests.fakes import GenResponse, daily_quota_exhausted, mock_gemini
from tests.test_tutor import SETTINGS, _ask, _llm_json, _service, chunks  # noqa: F401  (fixture)

CASES = scoring.load_cases(run_eval.FIXTURE)


def _record(**kw: Any) -> dict[str, Any]:
    base = {
        "status": "answered",
        "answer": "Every action has an equal and opposite reaction [E1].",
        "premise_correction": None,
        "clarification_question": None,
        "awaiting_student_attempt": False,
        "citations": [{"evidence_id": "E1", "chunk_id": "NCERT-9SCI-2026-CH06-s6.6-001", "category": "x"}],
        "evidence": [
            {"chunk_id": "NCERT-9SCI-2026-CH06-s6.6-001", "category": "x", "score": 0.8, "cited": True}
        ],
        "warnings": [],
    }
    return {**base, **kw}


SPEC = {
    "q": "What is the third law?",
    "expect_status": ["answered"],
    "sources": [r"NCERT-9SCI-2026-CH06-s6\.6-"],
    "must_mention": [["equal"], ["opposite"]],
}


# ------------------------------------------------------------------------------------ fixture
def test_fixture_has_the_assessment_split_and_valid_rubrics() -> None:
    assert len(CASES) == 9 and scoring.check_category_counts(CASES) == []
    multi = [c for c in CASES if c["category"] == "multi_turn"]
    assert all(4 <= len(c["turns"]) <= 6 for c in multi)  # "4-6 exchanges"
    assert sum(len(c["turns"]) for c in CASES) == 24
    for case in CASES:
        assert case["source"] and case["rubric"] and case["title"]
        for turn in case["turns"]:
            if "answered" in turn["expect_status"] and turn["expect_status"] == ["answered"]:
                assert turn.get("sources"), f"{case['id']}: an answered-only turn needs a source rubric"


def test_fixture_covers_ambiguity_unsupported_false_premise_and_isolation() -> None:
    turns = [t for c in CASES for t in c["turns"]]
    assert any(
        "clarification_needed" in t["expect_status"] and "answered" not in t["expect_status"] for t in turns
    )
    assert any((t.get("expect") or {}).get("premise_correction") for t in turns)
    assert any(t.get("new_session", {}).get("student") not in (None, "STU_002") for t in turns)
    assert {c.get("mode", "learn") for c in CASES} == {"learn", "challenge", "research"}


def test_fixture_questions_are_new_not_the_tuning_questions() -> None:
    tuned = (run_eval.BACKEND_DIR / "scripts" / "chat_demo.py").read_text(encoding="utf-8")
    tuned += (run_eval.BACKEND_DIR / "scripts" / "answer_quality_check.py").read_text(encoding="utf-8")
    for case in CASES:
        for turn in case["turns"]:
            assert turn["q"] not in tuned


def test_load_cases_rejects_bad_structure(tmp_path: Path) -> None:
    bad = tmp_path / "c.yaml"
    bad.write_text(
        "cases:\n  - id: X\n    category: nope\n    student: S\n"
        "    turns: [{q: a, expect_status: [answered]}]\n"
    )
    with pytest.raises(ValueError, match="unknown category"):
        scoring.load_cases(bad)
    bad.write_text("cases:\n  - id: X\n    category: contemporary\n    student: S\n    turns: [{q: a}]\n")
    with pytest.raises(ValueError, match="expect_status"):
        scoring.load_cases(bad)


# ------------------------------------------------------------------------------------ scoring
def test_correct_grounded_turn_passes_both_levels() -> None:
    s = scoring.score_turn(SPEC, _record(), "rag")
    assert s["behaviour_pass"] and s["grounded_pass"] and not s["failed"]
    assert s["checks"]["retrieval"] and s["checks"]["citation"] and s["checks"]["citation_valid"]
    assert s["checks"]["verdict"] is None  # not applicable


def test_citing_the_wrong_source_fails_grounded_only() -> None:
    rec = _record(
        citations=[{"evidence_id": "E1", "chunk_id": "NASA-GRC-NEWTONS-LAWS-sintro-001", "category": "x"}]
    )
    s = scoring.score_turn(SPEC, rec, "rag")
    assert s["behaviour_pass"] and s["checks"]["retrieval"] and s["checks"]["citation"] is False
    assert s["grounded_pass"] is False


def test_removed_citation_marker_makes_citations_invalid() -> None:
    s = scoring.score_turn(SPEC, _record(warnings=["unknown_citation_removed:E9"]), "rag")
    assert s["checks"]["citation_valid"] is False and s["grounded_pass"] is False


def test_direct_variant_has_no_grounded_level() -> None:
    s = scoring.score_turn(SPEC, _record(citations=[], evidence=[]), "direct")
    assert s["behaviour_pass"] and s["grounded_pass"] is None
    assert s["checks"]["retrieval"] is None and s["checks"]["citation_valid"] is None


def test_wrong_status_missing_content_and_forbidden_content_fail() -> None:
    assert (
        scoring.score_turn(SPEC, _record(status="insufficient_evidence"), "rag")["checks"]["status"] is False
    )
    assert (
        scoring.score_turn(SPEC, _record(answer="It is about pairs."), "rag")["checks"]["must_mention"]
        is False
    )
    spec = {**SPEC, "must_not": ["seat ?belt"]}
    assert (
        scoring.score_turn(spec, _record(answer="equal opposite, like a seat belt"), "rag")["checks"][
            "must_not"
        ]
        is False
    )


def test_mode_expectations() -> None:
    challenge = {"q": "x", "expect_status": ["answered"], "expect": {"verdict": "(Not quite|Partly correct)"}}
    assert scoring.score_turn(challenge, _record(answer="**Not quite.** Mass matters."), "direct")["checks"][
        "verdict"
    ]
    assert (
        scoring.score_turn(challenge, _record(answer="**Correct.** Yes."), "direct")["checks"]["verdict"]
        is False
    )
    asks = {"q": "x", "expect_status": ["answered"], "expect": {"awaiting_student_attempt": True}}
    assert (
        scoring.score_turn(asks, _record(awaiting_student_attempt=False), "direct")["behaviour_pass"] is False
    )
    premise = {"q": "x", "expect_status": ["answered"], "expect": {"premise_correction": True}}
    assert scoring.score_turn(premise, _record(premise_correction="Rockets push on gas."), "direct")[
        "behaviour_pass"
    ]
    assert (
        scoring.score_turn(premise, _record(answer="Rockets push gas out."), "direct")["behaviour_pass"]
        is False
    )


def test_percentile_is_nearest_rank() -> None:
    assert scoring.percentile([], 50) is None
    assert scoring.percentile([5, 1, 3, 2, 4], 50) == 3
    assert scoring.percentile(list(range(1, 21)), 95) == 19


# ------------------------------------------------------------------------------------ runners
def test_pass_through_rewriter_embeds_the_raw_question() -> None:
    r = run_eval.PassThroughRewriter().rewrite("Why then?", ["history"], None)  # type: ignore[arg-type]
    assert r.method == "not_needed" and r.query == "Why then?"


def _direct(*script: Any) -> tuple[run_eval.DirectRunner, Any]:
    api = mock_gemini(*script)
    llm = GeminiClient(SETTINGS, client=api, sleep=api.sleeps.append)
    from app.services.deadline import Deadline

    return run_eval.DirectRunner(llm, lambda: Deadline(60), SETTINGS), api


def _direct_json(**kw: Any) -> str:
    data = {
        "status": "answered",
        "answer_markdown": "Equal and opposite.",
        "premise_correction": "",
        "clarification_question": "",
        "awaiting_student_attempt": False,
    }
    return json.dumps({**data, **kw})


def test_direct_runner_answers_without_evidence_and_keeps_history() -> None:
    runner, api = _direct(
        GenResponse(_direct_json()), GenResponse(_direct_json(answer_markdown="Yes, in space too."))
    )
    runner.start({}, "STU_002")
    first = runner.ask("STU_002", "What is the third law?", "learn")
    assert first["status"] == "answered" and first["citations"] == [] and first["evidence"] == []
    assert (
        first["tokens"] == {"input": 100, "output": 50, "thoughts": 20}
        and first["requests"]["generation"] == 1
    )
    second = runner.ask("STU_002", "Does it work in space?", "research")
    assert second["history_turns"] == 2
    body = api.bodies()[1]
    assert (
        "<student_question>\nDoes it work in space?" in body["contents"]
        and "What is the third law?" in body["contents"]
    )
    assert "NASA or ISRO" in json.dumps(body)  # research style in the system instruction
    assert body["schema"]["required"][0] == "status"
    runner.start({}, "STU_004")  # a new session forgets the history
    assert runner.history == []


def test_direct_runner_reports_provider_error_and_invalid_output() -> None:
    runner, _ = _direct(daily_quota_exhausted())
    rec = runner.ask("STU_002", "q", "learn")
    assert rec["status"] == "provider_error" and rec["error_category"] == "quota_exhausted"
    runner, _ = _direct(GenResponse("not json"))
    assert runner.ask("STU_002", "q", "learn")["status"] == "invalid_output"


def test_record_from_a_real_tutor_response(chunks: list) -> None:  # noqa: F811
    service, _ = _service(GenResponse(_llm_json()))
    answer = _ask(service)
    response = TutorResponse(
        **answer.model_dump(),
        message_id=uuid.uuid4(),
        student_message_id=uuid.uuid4(),
        session_id="S",
        client_message_id="c",
        created_at=datetime.now(UTC),
    )
    rec = run_eval.record_from_response(response)
    assert rec["status"] == "answered"
    assert rec["citations"][0]["chunk_id"] == "NCERT-TEST-s6.1-001"
    assert rec["evidence"][0]["cited"] and rec["requests"]["generation"] == 1
    assert rec["tokens"] == {"input": 100, "output": 50, "thoughts": 20} and rec["waited_s"] == 0


class FakeRunner:
    """Answers every turn correctly for a grounded variant, from the case's own rubric."""

    def __init__(self) -> None:
        self.starts: list[str] = []

    def start(self, case: dict[str, Any], student: str) -> None:
        self.starts.append(student)

    def ask(self, student: str, question: str, mode: str) -> dict[str, Any]:
        spec = next(t for c in CASES for t in c["turns"] if t["q"] == question)
        words = " ".join(_example(g[0]) for g in spec.get("must_mention", []))
        expect = spec.get("expect") or {}
        verdict = re.sub(r"[()]", "", expect.get("verdict", "")).split("|")[0]
        chunk = _example(spec["sources"][0]) + "-001" if spec.get("sources") else "NONE"
        return _record(
            status=spec["expect_status"][0],
            answer=f"**{verdict}** {words} [E1]" if verdict else f"{words} [E1]",
            premise_correction="Not so." if expect.get("premise_correction") else None,
            awaiting_student_attempt=expect.get("awaiting_student_attempt", False),
            citations=[{"evidence_id": "E1", "chunk_id": chunk, "category": "x"}],
            evidence=[{"chunk_id": chunk, "category": "x", "score": 0.8, "cited": True}],
            requests={"generation": 1, "embedding": 1},
            tokens={"input": 10, "output": 5, "thoughts": 0},
            waited_s=0.0,
        )


def _example(pattern: str) -> str:
    """A literal string matching a simple rubric regex (enough for the fixture's first alternatives)."""
    text = pattern.replace("\\.", ".").replace("\\s*", " ").replace("?", "").replace("(?<![\\d.])", "")
    text = re.sub(r"\(\\\\,\|\\\\ \)", "", text)
    text = re.sub(r"\(\\\\text\\\{\\s\*\)", "", text)
    return re.split(r"[(\[|\\]", text)[0].strip() or "x"


def test_run_case_scores_every_turn_and_switches_student_for_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_eval.time, "sleep", lambda _s: None)
    mt4 = next(c for c in CASES if c["id"] == "MT4")
    runner = FakeRunner()
    run = run_eval.run_case(runner, "rag", mt4, 0, lambda _m: None)
    assert runner.starts == ["STU_002", "STU_004"]
    assert [t["turn_index"] for t in run["turns"]] == [1, 2, 3, 4, 5]
    assert run["turns"][4]["student"] == "STU_004"


def test_crashing_turn_is_recorded_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_eval.time, "sleep", lambda _s: None)

    class Boom(FakeRunner):
        def ask(self, student: str, question: str, mode: str) -> dict[str, Any]:
            raise RuntimeError("db down")

    run = run_eval.run_case(Boom(), "rag", CASES[-1], 0, lambda _m: None)
    assert run["turns"][0]["status"] == "runner_error" and run["turns"][0]["score"]["failed"]


def test_summary_and_markdown_have_denominators(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(run_eval.time, "sleep", lambda _s: None)
    runs = [run_eval.run_case(FakeRunner(), "rag", c, 0, lambda _m: None) for c in CASES[-3:]]
    runs.append(run_eval.run_case(FakeRunner(), "direct", CASES[-1], 0, lambda _m: None))
    runs[0]["turns"][0]["status"] = "provider_error"
    runs[0]["turns"][0]["error_category"] = "quota_exhausted"
    runs[0]["turns"][0]["score"] = scoring.score_turn(CASES[-3]["turns"][0], runs[0]["turns"][0], "rag")
    results = {
        "meta": {
            "started": "t",
            "fixture": "f",
            "fixture_sha256": "0" * 64,
            "prompt_version": "p",
            "models": {"generation": "g", "fallback": "f", "embedding": "e"},
        },
        "runs": runs,
    }
    summary = scoring.summarize(results)
    rag = summary["rag"]
    assert rag["cases"] == {"pass": 2, "of": 3, "rate": 0.667}
    assert rag["turns"] == 3 and rag["quota_events"] == 1 and len(rag["failures"]) == 1
    assert rag["latency_ms"]["n"] == 3 and rag["requests"]["generation"] == 3
    assert summary["direct"]["grounded"] is None
    md = run_eval.write_report(tmp_path / "r.json", results)
    text = md.read_text(encoding="utf-8")
    assert "| Cases passed | 2/3 (67%) | 1/1 (100%) |" in text and "Turns, grounded pass" in text
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["summary"]["rag"]["turns"] == 3


def test_report_only_mode_rescores_without_api_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(run_eval.time, "sleep", lambda _s: None)
    run = run_eval.run_case(FakeRunner(), "rag", CASES[-1], 0, lambda _m: None)
    run["turns"][0]["score"] = {"stale": True}
    path = tmp_path / "r.json"
    path.write_text(
        json.dumps(
            {
                "meta": {
                    "started": "t",
                    "fixture": "f",
                    "fixture_sha256": "0" * 64,
                    "models": {"generation": "g", "fallback": "f", "embedding": "e"},
                },
                "runs": [run],
            }
        ),
        encoding="utf-8",
    )
    assert run_eval.main(["--report", str(path)], out=lambda _m: None) == 0
    assert (
        json.loads(path.read_text(encoding="utf-8"))["runs"][0]["turns"][0]["score"]["behaviour_pass"] is True
    )


def test_rerun_failed_drops_only_cases_cut_short_and_reports_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(run_eval.time, "sleep", lambda _s: None)
    good = run_eval.run_case(FakeRunner(), "rag", CASES[-1], 0, lambda _m: None)
    bad = run_eval.run_case(FakeRunner(), "rag", CASES[-2], 0, lambda _m: None)
    bad["turns"][0].update(status="provider_error", error_category="quota_exhausted")
    bad["turns"][0]["score"] = scoring.score_turn(CASES[-2]["turns"][0], bad["turns"][0], "rag")
    kept, dropped = run_eval.drop_failed_runs([good, bad])
    assert kept == [good] and dropped == [bad]
    results = {
        "meta": {
            "started": "t",
            "fixture": "f",
            "fixture_sha256": "0" * 64,
            "models": {"generation": "g", "fallback": "f", "embedding": "e"},
        },
        "runs": kept,
        "superseded_runs": dropped,
    }
    text = run_eval.write_report(tmp_path / "r.json", results).read_text(encoding="utf-8")
    assert "`rag` CK1 turn 1: provider_error (quota_exhausted)" in text
    assert run_eval.main(["--rerun-failed"], out=lambda _m: None) == 2  # needs --resume
