"""Course map endpoints.

The contract Laravel codes against: internal-only access, a proposal shape that
survives JSON, and the guarantee that no route here confirms anything.

Generation is stubbed, because what is under test is the surface rather than the
pipeline. The pipeline has its own tests, with and without a database.
"""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.course_intelligence.schemas import (
    CourseMapProposal,
    CoverageAssessment,
    CoverageStatus,
    ProposedTopic,
    ScopeStatus,
)
from app.course_intelligence.vocabulary import merge_key
from app.main import app

AUTH = {"X-Internal-Key": get_settings().internal_api_key}
COURSE = uuid4()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def topic(title: str, coverage: CoverageStatus = CoverageStatus.ADEQUATE):
    return ProposedTopic(
        title=title,
        origin_key=merge_key(title),
        scope_status=ScopeStatus.CONFIRMED_SCOPE,
        coverage=CoverageAssessment(status=coverage, confidence=0.8),
    )


@pytest.fixture
def stub_generation(monkeypatch):
    """Replace generation and persistence, leaving the routes themselves real."""
    proposal = CourseMapProposal(
        course_uuid=COURSE,
        topics=[topic("Addition"), topic("Division", CoverageStatus.MISSING)],
        has_scope_anchor=True,
    )

    monkeypatch.setattr(
        "app.api.v1.course_map.generate_proposal",
        lambda session, course_uuid, confirmed=None: proposal.model_copy(deep=True),
    )
    monkeypatch.setattr(
        "app.api.v1.course_map.save_proposal", lambda session, proposal: None
    )
    monkeypatch.setattr(
        "app.api.v1.course_map.session_scope", _null_session_scope
    )
    return proposal


class _NullSession:
    def execute(self, *args, **kwargs):  # pragma: no cover - never reached
        raise AssertionError("stubbed routes must not touch the database")


def _null_session_scope():
    from contextlib import contextmanager

    @contextmanager
    def scope():
        yield _NullSession()

    return scope()


# --- access -----------------------------------------------------------------------


def test_propose_requires_the_internal_key(client: TestClient) -> None:
    response = client.post(
        "/api/v1/course-map/propose", json={"course_uuid": str(COURSE)}
    )

    assert response.status_code == 401


def test_diff_requires_the_internal_key(client: TestClient) -> None:
    response = client.post(
        "/api/v1/course-map/diff",
        json={
            "course_uuid": str(COURSE),
            "confirmed_map": {"course_uuid": str(COURSE), "topics": []},
        },
    )

    assert response.status_code == 401


def test_a_course_uuid_is_required(client: TestClient) -> None:
    response = client.post("/api/v1/course-map/propose", json={}, headers=AUTH)

    assert response.status_code == 422


# --- the response contract ---------------------------------------------------------


def test_a_proposal_comes_back_with_its_topics_and_metrics(
    client: TestClient, stub_generation
) -> None:
    response = client.post(
        "/api/v1/course-map/propose",
        json={"course_uuid": str(COURSE), "persist": False},
        headers=AUTH,
    )

    assert response.status_code == 200
    body = response.json()
    assert [t["title"] for t in body["proposal"]["topics"]] == [
        "Addition",
        "Division",
    ]
    assert "unsupported_topic_rate" in body["metrics"]


def test_a_proposal_is_never_returned_as_confirmed(
    client: TestClient, stub_generation
) -> None:
    """No route here can confirm anything. Only the student can."""
    body = client.post(
        "/api/v1/course-map/propose",
        json={"course_uuid": str(COURSE), "persist": False},
        headers=AUTH,
    ).json()

    assert body["proposal"]["status"] == "needs_review"


def test_every_topic_carries_the_origin_key_a_rename_depends_on(
    client: TestClient, stub_generation
) -> None:
    body = client.post(
        "/api/v1/course-map/propose",
        json={"course_uuid": str(COURSE), "persist": False},
        headers=AUTH,
    ).json()

    assert all(t["origin_key"] for t in body["proposal"]["topics"])


def test_scope_and_coverage_are_reported_separately(
    client: TestClient, stub_generation
) -> None:
    """The distinction the whole phase turns on, visible in the payload."""
    body = client.post(
        "/api/v1/course-map/propose",
        json={"course_uuid": str(COURSE), "persist": False},
        headers=AUTH,
    ).json()

    division = next(
        t for t in body["proposal"]["topics"] if t["title"] == "Division"
    )
    assert division["scope_status"] == "confirmed_scope"
    assert division["coverage"]["status"] == "missing"


# --- diffing ------------------------------------------------------------------------


def test_diff_reports_changes_against_the_confirmed_map(
    client: TestClient, stub_generation
) -> None:
    response = client.post(
        "/api/v1/course-map/diff",
        json={
            "course_uuid": str(COURSE),
            "confirmed_map": {
                "course_uuid": str(COURSE),
                "topics": [
                    {
                        "uuid": str(uuid4()),
                        "title": "Addition",
                        "origin_key": merge_key("Addition"),
                    }
                ],
            },
        },
        headers=AUTH,
    )

    assert response.status_code == 200
    changes = response.json()["proposal"]["changes"]
    assert any(c["change_type"] == "topic_added" for c in changes)


def test_diff_honours_an_exclusion(client: TestClient, stub_generation) -> None:
    response = client.post(
        "/api/v1/course-map/diff",
        json={
            "course_uuid": str(COURSE),
            "confirmed_map": {
                "course_uuid": str(COURSE),
                "topics": [
                    {
                        "uuid": str(uuid4()),
                        "title": "Addition",
                        "origin_key": merge_key("Addition"),
                        "excluded": True,
                    }
                ],
            },
        },
        headers=AUTH,
    )

    titles = [t["title"] for t in response.json()["proposal"]["topics"]]
    assert titles == ["Division"]
