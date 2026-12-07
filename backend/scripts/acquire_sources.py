"""Download every manifest source into data/raw/sources/ (git-ignored).

Usage (from backend/):
    uv run python -m scripts.acquire_sources [--force] [--only SOURCE_ID ...]

Already-downloaded files whose SHA-256 matches the log are skipped unless --force.
Exit codes: 0 all sources present · 1 at least one download failed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingestion.acquire import AcquisitionError, acquire, build_client
from app.ingestion.manifest import load_manifest


def main(argv: list[str] | None = None, out: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--only", nargs="*", default=None, help="limit to these source IDs")
    args = parser.parse_args(argv)

    specs = [s for s in load_manifest().sources if not args.only or s.source_id in args.only]
    failures = 0
    with build_client() as client:
        for spec in specs:
            try:
                a = acquire(spec, client, force=args.force)
            except AcquisitionError as exc:
                failures += 1
                out(f"[FAIL] {exc}")
                continue
            out(
                f"[OK]   {spec.source_id:<26} {a.size_bytes:>9} B  sha256 {a.sha256[:12]}  "
                f"accessed {a.access_date}  last-modified: {a.http_last_modified or 'n/a'}"
            )
    out(f"{len(specs) - failures}/{len(specs)} sources present")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
