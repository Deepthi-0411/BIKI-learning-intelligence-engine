"""Download manifest sources into ``data/raw/sources/`` (git-ignored) and record provenance.

Each download writes ``<source_id>.<pdf|html>`` plus an entry in ``data/raw/sources/acquisition.json``:
SHA-256, size, access date, final URL, content type and the HTTP ``Last-Modified`` header
(a server file timestamp, recorded for traceability, never used as a publication date).

Only URLs from the committed manifest are fetched. There is no crawling.
"""

from __future__ import annotations

import hashlib
import json
import ssl
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.core.config import REPO_ROOT
from app.ingestion.manifest import SourceSpec

RAW_DIR = REPO_ROOT / "data" / "raw" / "sources"
LOG_PATH = RAW_DIR / "acquisition.json"
USER_AGENT = "biki-academic-ai/0.1 (educational RAG prototype; manifest-listed pages only)"
TIMEOUT_S = 60.0
MAX_BYTES = 50 * 1024 * 1024
EXPECTED_TYPES = {"pdf": "application/pdf", "html": "text/html"}


class AcquisitionError(Exception):
    pass


@dataclass(frozen=True)
class Acquisition:
    source_id: str
    url: str
    final_url: str
    path: str  # relative to the repository root
    sha256: str
    size_bytes: int
    content_type: str
    http_last_modified: str | None
    accessed_at: str  # ISO-8601 UTC

    @property
    def access_date(self) -> str:
        return self.accessed_at[:10]


def read_log(log_path: Path = LOG_PATH) -> dict[str, Acquisition]:
    if not log_path.exists():
        return {}
    data = json.loads(log_path.read_text(encoding="utf-8"))
    return {k: Acquisition(**v) for k, v in data.items()}


def _write_log(entries: dict[str, Acquisition], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: asdict(v) for k, v in sorted(entries.items())}
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def acquire(
    spec: SourceSpec,
    client: httpx.Client,
    raw_dir: Path = RAW_DIR,
    log_path: Path = LOG_PATH,
    force: bool = False,
) -> Acquisition:
    """Download one source unless it is already present (``force`` re-downloads)."""
    log = read_log(log_path)
    target = raw_dir / spec.raw_filename
    if not force and spec.source_id in log and target.exists():
        existing = log[spec.source_id]
        if hashlib.sha256(target.read_bytes()).hexdigest() == existing.sha256:
            return existing

    url = str(spec.url)
    try:
        response = client.get(url)
    except httpx.HTTPError as exc:
        raise AcquisitionError(f"{spec.source_id}: {type(exc).__name__} fetching {url}") from exc
    if response.status_code != 200:
        raise AcquisitionError(f"{spec.source_id}: HTTP {response.status_code} for {url}")
    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != EXPECTED_TYPES[spec.format]:
        raise AcquisitionError(
            f"{spec.source_id}: expected {EXPECTED_TYPES[spec.format]}, got {content_type!r}"
        )
    body = response.content
    if len(body) > MAX_BYTES:
        raise AcquisitionError(f"{spec.source_id}: {len(body)} bytes exceeds the {MAX_BYTES} byte limit")

    raw_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    entry = Acquisition(
        source_id=spec.source_id,
        url=url,
        final_url=str(response.url),
        path=target.relative_to(REPO_ROOT).as_posix() if target.is_relative_to(REPO_ROOT) else str(target),
        sha256=hashlib.sha256(body).hexdigest(),
        size_bytes=len(body),
        content_type=content_type,
        http_last_modified=response.headers.get("last-modified"),
        accessed_at=datetime.now(UTC).replace(microsecond=0).isoformat(),
    )
    log[spec.source_id] = entry
    _write_log(log, log_path)
    return entry


def build_client() -> httpx.Client:
    # Verify certificates against the operating system's trust store. httpx's default (certifi)
    # cannot build ncert.nic.in's chain on Windows; the OS store can. Verification stays on.
    return httpx.Client(
        follow_redirects=True,
        timeout=TIMEOUT_S,
        headers={"User-Agent": USER_AGENT},
        verify=ssl.create_default_context(),
    )
