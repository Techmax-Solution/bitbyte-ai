"""Contract tests for the Laravel <-> AI job surface.

These encode the integration contract. If a change breaks one of these, it is a
breaking change for the backend team, not just a local refactor.
"""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app

KEY = get_settings().internal_api_key
AUTH = {"X-Internal-Key": KEY}


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _payload() -> dict:
    return {
        "job_type": "document_processing",
        "course_uuid": str(uuid4()),
        "correlation_id": "corr-abc-123",
        "payload": {"material_uuid": str(uuid4())},
    }


def test_health_is_unauthenticated(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_submit_requires_internal_key(client: TestClient) -> None:
    response = client.post("/api/v1/jobs", json=_payload())
    assert response.status_code == 401


def test_submit_returns_202_and_queued_job(client: TestClient) -> None:
    response = client.post("/api/v1/jobs", json=_payload(), headers=AUTH)
    assert response.status_code == 202
    body = response.json()
    assert body["state"] == "queued"
    assert body["correlation_id"] == "corr-abc-123"
    assert body["job_uuid"]


def test_correlation_id_survives_round_trip(client: TestClient) -> None:
    created = client.post("/api/v1/jobs", json=_payload(), headers=AUTH).json()
    fetched = client.get(
        f"/api/v1/jobs/{created['job_uuid']}", headers=AUTH
    ).json()
    assert fetched["correlation_id"] == created["correlation_id"]
    assert fetched["job_uuid"] == created["job_uuid"]


def test_unknown_job_returns_404(client: TestClient) -> None:
    response = client.get(f"/api/v1/jobs/{uuid4()}", headers=AUTH)
    assert response.status_code == 404


def test_cancel_moves_job_to_terminal_state(client: TestClient) -> None:
    created = client.post("/api/v1/jobs", json=_payload(), headers=AUTH).json()
    cancelled = client.post(
        f"/api/v1/jobs/{created['job_uuid']}/cancel", headers=AUTH
    ).json()
    assert cancelled["state"] == "cancelled"


def test_invalid_job_type_is_rejected(client: TestClient) -> None:
    bad = _payload() | {"job_type": "definitely_not_a_job"}
    response = client.post("/api/v1/jobs", json=bad, headers=AUTH)
    assert response.status_code == 422
