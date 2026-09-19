"""The checks that stop a misconfigured service reaching a student.

Three failures this file exists to prevent, all of which are silent.

**Deploying on the published key.** `dev-only-change-me` is in the repository
and in `.env.example`. Anything running on it is open to anyone who can read
the source, and nothing about the running service would look wrong.

**Serving without the dependencies to serve.** With no embedding deployment
nothing is indexed, so retrieval returns nothing and every later phase honestly
reports "not enough evidence". The symptom appears four phases from the cause,
so readiness has to be answerable at deploy time.

**Leaking the key through timing.** String equality returns at the first
differing byte, so how long a rejection takes says how much of the guess was
right.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import app.main as main
from app.core.config import DEFAULT_INTERNAL_API_KEY, Settings
from app.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


# --- the published key must not reach a deployed environment ----------------------


@pytest.mark.parametrize("environment", ["production", "staging", "prod", "Production"])
def test_the_service_refuses_to_start_on_the_default_key(environment) -> None:
    """A warning would be the wrong response.

    Warnings are for things that might be a problem. This is one by definition,
    and failing at boot means it is found on the first deploy rather than in an
    incident.
    """
    with pytest.raises(ValidationError) as raised:
        Settings(environment=environment)

    assert "INTERNAL_API_KEY" in str(raised.value)


@pytest.mark.parametrize("environment", ["local", "test", "ci", "LOCAL"])
def test_a_local_environment_may_use_the_default_key(environment) -> None:
    """Developers should not need a secret to run the test suite."""
    assert Settings(environment=environment).internal_api_key == (
        DEFAULT_INTERNAL_API_KEY
    )


def test_a_real_key_is_accepted_anywhere() -> None:
    settings = Settings(environment="production", internal_api_key="x" * 43)

    assert settings.environment == "production"


def test_the_guard_only_objects_to_the_published_value() -> None:
    """Any other key is the operator's business, including a short one."""
    assert Settings(environment="production", internal_api_key="short").environment


# --- authentication ---------------------------------------------------------------


def test_a_missing_key_is_refused(client) -> None:
    response = client.post("/api/v1/assessments/attempts/start", json={})

    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_internal_key"


def test_a_wrong_key_is_refused(client) -> None:
    response = client.post(
        "/api/v1/assessments/attempts/start",
        headers={"X-Internal-Key": "wrong"},
        json={},
    )

    assert response.status_code == 401


def test_the_key_comparison_is_constant_time() -> None:
    """Asserted on the implementation, because the property is invisible.

    A timing test would be flaky on any shared runner, so this checks that the
    comparison used is the constant-time one rather than trying to measure it.
    """
    import inspect

    from app.api import deps

    source = inspect.getsource(deps.require_internal_auth)

    assert "compare_digest" in source
    assert "!= settings.internal_api_key" not in source


def test_a_key_of_a_different_length_is_refused_without_raising(client) -> None:
    """`compare_digest` rejects mismatched lengths; it must not error on them."""
    response = client.post(
        "/api/v1/assessments/attempts/start",
        headers={"X-Internal-Key": "a" * 200},
        json={},
    )

    assert response.status_code == 401


# --- liveness and readiness are different questions -------------------------------


def test_liveness_says_only_that_the_process_is_up(client) -> None:
    """A liveness probe that fails on a brief database outage gets the
    container killed, which does not fix a database."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_liveness_needs_no_key(client) -> None:
    assert client.get("/health").status_code == 200


def test_readiness_needs_no_key(client) -> None:
    assert client.get("/ready").status_code in {200, 503}


def test_readiness_reports_each_dependency_separately(client) -> None:
    body = client.get("/ready").json()

    assert set(body["checks"]) == {"database", "embeddings", "ocr"}
    assert body["status"] in {"ready", "not_ready"}


def test_readiness_names_embeddings_as_the_reason_when_unconfigured(
    client, monkeypatch
) -> None:
    """The message has to say what breaks, because the symptom is four phases
    away from this cause."""
    settings = main.settings
    monkeypatch.setattr(settings, "azure_openai_endpoint", "", raising=False)
    monkeypatch.setattr(settings, "azure_openai_key", "", raising=False)

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert "retrieval" in response.json()["checks"]["embeddings"]


def test_readiness_holds_traffic_back_rather_than_failing_requests(
    client, monkeypatch
) -> None:
    """503 so an orchestrator waits, rather than routing to an instance that
    will refuse everything it is sent."""
    settings = main.settings
    monkeypatch.setattr(settings, "azure_openai_endpoint", "", raising=False)

    assert client.get("/ready").status_code == 503


def test_ocr_unconfigured_is_reported_but_does_not_block_readiness(
    client, monkeypatch
) -> None:
    """PDFs with a text layer are read locally. Only scans need OCR."""
    settings = main.settings
    monkeypatch.setattr(settings, "ocr_enabled", True, raising=False)
    monkeypatch.setattr(settings, "azure_docint_endpoint", "", raising=False)
    monkeypatch.setattr(
        settings, "azure_openai_endpoint", "https://example.openai.azure.com/",
        raising=False,
    )
    monkeypatch.setattr(settings, "azure_openai_key", "k", raising=False)

    body = client.get("/ready").json()

    assert "scanned material will fail" in body["checks"]["ocr"]
    # Not one of the blocking checks.
    assert body["checks"]["embeddings"] == "configured"


# --- the example environment file must actually work ------------------------------


def test_the_example_env_matches_the_port_docker_compose_publishes() -> None:
    """Copying .env.example must produce a working setup.

    It previously said 5432 while docker-compose published 5433, so the first
    thing a new developer did was fail to connect to a database that was
    running.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    example = (root / ".env.example").read_text(encoding="utf-8")
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")

    published = "5433:5432"
    assert published in compose
    assert "localhost:5433" in example


def test_the_example_env_documents_every_setting_that_has_no_safe_default() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    example = (root / ".env.example").read_text(encoding="utf-8")

    for required in (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_KEY",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
        "INTERNAL_API_KEY",
        "DATABASE_URL",
    ):
        assert required in example, required


def test_the_example_env_names_only_settings_the_config_reads() -> None:
    """A variable that is advertised and ignored is worse than an absent one:
    somebody sets it and waits for an effect that never comes."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    example = (root / ".env.example").read_text(encoding="utf-8")

    known = {name.upper() for name in Settings.model_fields}
    advertised = [
        line.split("=", 1)[0].strip()
        for line in example.splitlines()
        if "=" in line and not line.strip().startswith("#")
    ]
    unread = [name for name in advertised if name not in known]

    # ANTHROPIC_API_KEY is the one exception and is commented as unused today.
    assert unread == ["ANTHROPIC_API_KEY"]
    assert "Not read today" in example
