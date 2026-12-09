"""Evaluate the imported dataset answers and build each student's initial learning state.

    uv run python -m scripts.process_learning_history                 # all 50 answers
    uv run python -m scripts.process_learning_history --students STU_003 STU_004
    uv run python -m scripts.process_learning_history --rebuild-only  # re-derive from stored evaluations

Answers are processed per student in the order they were given (timestamp), one Gemini request
each (plus one embedding request), and stored as they finish, so an interrupted run resumes where
it stopped: already evaluated answers (same evaluator version) are skipped. The original dataset
rows are only read. A per-day quota error stops the run (exit 3); other failures are reported and
skipped (exit 1 at the end). Requires GEMINI_API_KEY, a migrated database and the imported dataset.
"""

from __future__ import annotations

import argparse
import sys
import time

from sqlalchemy import select

from app.api.deps import build_conversation_service
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.database.session import build_engine, build_session_factory
from app.learning.evaluator import AnswerEvaluator, EvaluationFailed
from app.learning.service import LearningService
from app.learning.taxonomy import load_taxonomy
from app.models import AssessmentInteraction


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--students", nargs="*", help="Only these student IDs")
    parser.add_argument("--pause-s", type=float, default=0.0, help="Wait between answers (free-tier pacing)")
    parser.add_argument("--rebuild-only", action="store_true", help="No model calls; re-derive history")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging("WARNING")  # keep the per-answer lines readable
    taxonomy = load_taxonomy()
    factory = build_session_factory(build_engine(settings))
    if args.rebuild_only:
        service = LearningService(taxonomy)
    else:
        if not settings.gemini_key_configured:
            print("GEMINI_API_KEY is not set.", file=sys.stderr)
            return 2
        tutor = build_conversation_service(settings).tutor
        service = LearningService(taxonomy, AnswerEvaluator(settings, tutor, taxonomy))
    print(f"evaluator version {service.version}")

    failures = 0
    with factory() as db:
        service.sync_taxonomy(db)
        db.commit()
        query = select(AssessmentInteraction).order_by(
            AssessmentInteraction.student_id,
            AssessmentInteraction.timestamp,
            AssessmentInteraction.session_id,
        )
        if args.students:
            query = query.where(AssessmentInteraction.student_id.in_(args.students))
        interactions = list(db.scalars(query))
        students = list(dict.fromkeys(ia.student_id for ia in interactions))
        if args.rebuild_only:
            for sid in students:
                service.rebuild(db, sid)
            db.commit()
            print(f"rebuilt {len(students)} students")
            return 0
        for n, ia in enumerate(interactions, start=1):
            tag = f"[{n:2d}/{len(interactions)}] {ia.session_id} t{ia.turn_id}"
            try:
                row, created = service.evaluate_interaction(db, ia)
            except EvaluationFailed as exc:
                db.rollback()
                print(f"{tag}  FAILED {exc.kind}: {str(exc)[:120]}")
                if exc.kind == "quota_exhausted":
                    print("Daily quota exhausted: stopping. Re-run later; finished answers are kept.")
                    return 3
                failures += 1
                continue
            note = "" if created else "  (already evaluated)"
            warn = f"  warnings={len(row.diagnostics.get('warnings', []))}" if created else ""
            code = f" {row.misconception_code}" if row.misconception_code else ""
            print(f"{tag}  {row.concept_id:30s} {row.verdict:25s} {row.reasoning:7s}{code}{warn}{note}")
            if created and args.pause_s:
                time.sleep(args.pause_s)
    print(f"done: {len(interactions) - failures} evaluated or present, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
