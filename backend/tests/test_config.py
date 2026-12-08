"""Settings validation and secret handling. No database needed."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.main import create_app

ENV_VARS = (
    "DATABASE_URL",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "GROQ_API_KEY",
    "GROQ_GENERATION_MODEL",
    "GROQ_REASONING_EFFORT",
    "COHERE_API_KEY",
    "COHERE_EMBEDDING_MODEL",
    "COHERE_EMBEDDING_DIMENSIONS",
    "APP_ENV",
    "LOG_LEVEL",
    "DB_READY_TIMEOUT_SECONDS",
    "DB_CONNECT_TIMEOUT_S",
)
PASSWORD = "Sup3r-Secret-Pw!"
API_KEY = "gsk-fake-key-for-tests-only"
COHERE_KEY = "co-fake-key-for-tests-only"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def make(**kwargs: object) -> Settings:
    # _env_file=None: ignore the developer's .env files so tests are deterministic.
    return Settings(_env_file=None, **kwargs)


def test_missing_database_config_gives_clear_error() -> None:
    with pytest.raises(ValidationError) as exc:
        make()
    message = str(exc.value)
    assert "Database is not configured" in message
    for name in ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD", "DATABASE_URL"):
        assert name in message


def test_partially_missing_values_are_named() -> None:
    with pytest.raises(ValidationError) as exc:
        make(postgres_db="x", postgres_user="u")
    assert "POSTGRES_PASSWORD" in str(exc.value)
    assert "POSTGRES_USER," not in str(exc.value)


def test_url_built_from_postgres_parts_uses_psycopg3() -> None:
    s = make(postgres_db="biki", postgres_user="u", postgres_password=PASSWORD)
    url = s.sqlalchemy_url
    assert url.drivername == "postgresql+psycopg"
    assert (url.host, url.port, url.database, url.username) == ("127.0.0.1", 5433, "biki", "u")


def test_plain_postgresql_database_url_is_normalised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", f"postgresql://u:{PASSWORD}@db.example:5432/biki")
    s = make()
    assert s.sqlalchemy_url.drivername == "postgresql+psycopg"


def test_model_ids_come_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_GENERATION_MODEL", "some-other-model")
    monkeypatch.setenv("COHERE_EMBEDDING_MODEL", "some-embedding-model")
    monkeypatch.setenv("COHERE_EMBEDDING_DIMENSIONS", "768")
    s = make(postgres_db="d", postgres_user="u", postgres_password="p")
    assert s.groq_generation_model == "some-other-model"
    assert s.cohere_embedding_model == "some-embedding-model" and s.cohere_embedding_dimensions == 768


def test_provider_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    s = make(postgres_db="d", postgres_user="u", postgres_password="p")
    assert s.groq_generation_model == "openai/gpt-oss-120b" and s.groq_reasoning_effort == "low"
    assert s.openai_generation_model == "gpt-6-luna" and s.generation_fallback_provider == "openai"
    assert s.cohere_embedding_model == "embed-v5.0-fast" and s.cohere_embedding_dimensions == 768
    assert s.groq_api_key is None and s.cohere_api_key is None
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "")
    assert make(postgres_db="d", postgres_user="u", postgres_password="p").groq_reasoning_effort is None
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "extreme")
    with pytest.raises(ValidationError, match="groq_reasoning_effort"):
        make(postgres_db="d", postgres_user="u", postgres_password="p")


def test_gemini_variables_are_loaded_securely(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", API_KEY)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    s = make(postgres_db="d", postgres_user="u", postgres_password="p")
    assert s.gemini_key_configured and s.gemini_api_key is not None
    assert s.gemini_model == "gemini-test-model"
    assert s.primary_generation_provider == "gemini"
    assert API_KEY not in repr(s) and API_KEY not in str(s)


def test_embedding_dimension_must_match_schema() -> None:
    with pytest.raises(ValidationError, match=r"vector\(768\)"):
        make(postgres_db="d", postgres_user="u", postgres_password="p", cohere_embedding_dimensions=1536)


def test_blank_api_key_means_not_configured() -> None:
    s = make(postgres_db="d", postgres_user="u", postgres_password="p", groq_api_key="  ", cohere_api_key="")
    assert s.groq_api_key is None and s.cohere_api_key is None
    assert s.groq_key_configured is False and s.cohere_key_configured is False


def test_secrets_never_appear_in_repr_or_safe_url() -> None:
    s = make(
        postgres_db="d",
        postgres_user="u",
        postgres_password=PASSWORD,
        groq_api_key=API_KEY,
        cohere_api_key=COHERE_KEY,
    )
    for rendered in (repr(s), str(s), s.model_dump_json(), s.database_url_for_logs()):
        assert PASSWORD not in rendered
        assert API_KEY not in rendered and COHERE_KEY not in rendered
    assert s.groq_key_configured is True and s.cohere_key_configured is True


def test_secrets_never_appear_in_startup_logs(caplog: pytest.LogCaptureFixture, capsys) -> None:
    s = make(
        postgres_db="d",
        postgres_user="u",
        postgres_password=PASSWORD,
        postgres_port=1,
        groq_api_key=API_KEY,
        cohere_api_key=COHERE_KEY,
        app_env="test",
    )
    with caplog.at_level(logging.INFO), TestClient(create_app(s)) as c:
        c.get("/health")
    out = capsys.readouterr().out
    assert "starting biki-academic-ai" in caplog.text
    for text in (caplog.text, out):
        assert PASSWORD not in text
        assert API_KEY not in text and COHERE_KEY not in text


def test_ready_timeout_default_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    base = {"postgres_db": "d", "postgres_user": "u", "postgres_password": "p"}
    assert make(**base).db_ready_timeout_seconds == 1
    monkeypatch.setenv("DB_READY_TIMEOUT_SECONDS", "5")
    s = make(**base)
    assert s.db_ready_timeout_seconds == 5
    assert s.db_connect_timeout_s == 3  # request pool timeout is independent


def test_ready_timeout_rejects_non_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DB_READY_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValidationError, match="db_ready_timeout_seconds"):
        make(postgres_db="d", postgres_user="u", postgres_password="p")


@pytest.mark.parametrize(
    "kwargs",
    [
        # model-level validator (database not configured): pydantic would echo the whole input dict
        {"groq_api_key": API_KEY, "cohere_api_key": COHERE_KEY, "postgres_password": PASSWORD},
        # field-level validators
        {
            "groq_api_key": API_KEY,
            "cohere_api_key": COHERE_KEY,
            "postgres_password": PASSWORD,
            "postgres_db": "d",
            "postgres_user": "u",
            "cohere_embedding_dimensions": 5,
        },
        {
            "groq_api_key": API_KEY,
            "cohere_api_key": COHERE_KEY,
            "postgres_password": PASSWORD,
            "postgres_db": "d",
            "postgres_user": "u",
            "groq_generation_model": "  ",
        },
    ],
    ids=["missing-db", "bad-dimensions", "blank-model"],
)
def test_validation_errors_never_echo_secrets(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError) as exc:
        make(**kwargs)
    # str/repr are what tracebacks and logs print. Structured forms (.errors()/.json()) still
    # carry raw inputs by pydantic design, so any code rendering them must pass include_input=False.
    rendered = " | ".join((str(exc.value), repr(exc.value), exc.value.json(include_input=False)))
    assert API_KEY not in rendered and COHERE_KEY not in rendered
    assert PASSWORD not in rendered
