from __future__ import annotations

from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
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
    assert body["alembic_revision"] == head == "0001_initial"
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
    for secret in (password, str(unreachable_db_url.port), unreachable_db_url.username, "postgresql"):
        assert secret not in r.text
    assert password not in caplog.text
    assert any(getattr(rec, "event", None) == "readiness_failed" for rec in caplog.records)


def test_request_id_is_echoed(client: TestClient) -> None:
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"


def test_openapi_documents_health_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "/health" in paths
    assert "503" in paths["/health/ready"]["get"]["responses"]
