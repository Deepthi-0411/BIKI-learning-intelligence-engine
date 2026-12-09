from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator

import pytest
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.engine import URL

from app import __version__
from app.main import create_app
from tests.conftest import alembic_config, settings_for


def test_health_returns_200(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "app": "biki-academic-ai",
        "version": __version__,
        "environment": "test",
    }
    assert r.headers.get("X-Request-ID")


def test_health_does_not_touch_database(unreachable_db_url: URL) -> None:
    # Liveness must succeed even when the database is down.
    with TestClient(create_app(settings_for(unreachable_db_url))) as c:
        assert c.get("/health").status_code == 200


def test_ready_returns_200_with_pgvector_and_revision(client: TestClient, migrated_db: URL) -> None:
    head = ScriptDirectory.from_config(alembic_config(migrated_db)).get_current_head()
    r = client.get("/health/ready")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"database": "ok", "pgvector": "ok", "migrations": "ok"}
    assert body["pgvector_version"]  # e.g. "0.8.7"
    assert body["pgvector_version"][0].isdigit()
    assert body["alembic_revision"] == head == "0004_learning_intelligence"
    assert body["error"] is None


def test_ready_returns_503_when_database_unreachable(unreachable_db_url: URL, caplog) -> None:
    settings = settings_for(unreachable_db_url)
    password = settings.sqlalchemy_url.password
    with TestClient(create_app(settings)) as c:
        r = c.get("/health/ready")

    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["database"] == "unreachable"
    assert body["error"] == "database_unavailable"
    assert body["pgvector_version"] is None and body["alembic_revision"] is None

    # No connection details leak into the response or the logs.
    url = unreachable_db_url
    forbidden = (
        password,
        url.username,
        url.database,
        f"{url.host}:{url.port}",
        str(url.port),
        "postgresql",
        "psycopg",
        "@",
        url.render_as_string(hide_password=True),
        url.render_as_string(hide_password=False),
    )
    for fragment in forbidden:
        assert fragment not in r.text, f"503 body leaks {fragment!r}"
    assert password not in caplog.text
    assert any(getattr(rec, "event", None) == "readiness_failed" for rec in caplog.records)


def test_ready_503_on_closed_port_is_fast(unreachable_db_url: URL) -> None:
    with TestClient(create_app(settings_for(unreachable_db_url))) as c:
        start = time.perf_counter()
        r = c.get("/health/ready")
        elapsed = time.perf_counter() - start
    print(f"closed port -> {r.status_code} in {elapsed * 1000:.0f} ms")
    assert r.status_code == 503
    assert elapsed < 1.6, f"took {elapsed:.2f}s"  # "well under 2 s" even on Windows


@pytest.fixture
def silent_server() -> Iterator[int]:
    """A TCP server that accepts connections but never speaks: simulates a hung or
    shutting-down Postgres, where only the connect timeout can end the attempt."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    accepted: list[socket.socket] = []
    stop = threading.Event()

    def accept_loop() -> None:
        server.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = server.accept()
                accepted.append(conn)
            except TimeoutError:
                continue
            except OSError:
                break

    thread = threading.Thread(target=accept_loop, daemon=True)
    thread.start()
    try:
        yield server.getsockname()[1]
    finally:
        stop.set()
        thread.join(timeout=2)
        for conn in accepted:
            conn.close()
        server.close()


def test_ready_503_on_unresponsive_server_is_bounded_by_ready_timeout(
    test_db_url: URL, silent_server: int
) -> None:
    # DB_READY_TIMEOUT_SECONDS=1 is enforced as a hard deadline in the endpoint, even though
    # libpq clamps the probe's own connect_timeout to 2 s (the request pool uses 3 s).
    settings = settings_for(test_db_url.set(host="127.0.0.1", port=silent_server))
    assert settings.db_ready_timeout_seconds == 1
    with TestClient(create_app(settings)) as c:
        start = time.perf_counter()
        r = c.get("/health/ready")
        elapsed = time.perf_counter() - start
    print(f"silent server -> {r.status_code} in {elapsed * 1000:.0f} ms")
    assert r.status_code == 503
    assert r.json()["error"] == "database_unavailable"
    assert elapsed < 1.6, f"took {elapsed:.2f}s"


def test_ready_engine_uses_ready_timeout_not_pool_timeout(unreachable_db_url: URL) -> None:
    settings = settings_for(unreachable_db_url, db_ready_timeout_seconds=4, db_connect_timeout_s=9)
    app = create_app(settings)
    seen: dict[str, object] = {}

    @event.listens_for(app.state.ready_engine, "do_connect")
    def capture(dialect, conn_rec, cargs, cparams):  # type: ignore[no-untyped-def]
        seen.update(cparams)

    with TestClient(app) as c:
        assert c.get("/health/ready").status_code == 503
    assert seen["connect_timeout"] == 4
    assert seen["options"] == "-c statement_timeout=4000"
    assert app.state.ready_engine is not app.state.engine


def test_request_id_is_echoed(client: TestClient) -> None:
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"


def test_openapi_documents_health_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "/health" in paths
    assert "503" in paths["/health/ready"]["get"]["responses"]
