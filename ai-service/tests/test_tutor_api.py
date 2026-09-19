"""Tutor endpoint contract.

The boundary Laravel codes against.

Two things are checked here that the unit tests cannot see. First, that the
routes are authenticated the same way as every other internal route, because an
unauthenticated tutor endpoint is an unauthenticated view of somebody's course
material. Second, that the request and response shapes actually round-trip -
`session_state` comes back in a form that can be sent straight into the next
call, which is the whole mechanism behind pause, resume and recovery.

The endpoints that need a database are exercised through the session layer
rather than over HTTP, because retrieval against Postgres belongs to the Phase
2 integration tests and running it again here would test the same thing twice
while making this file need Docker.
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.tutor import session as tutor_session
from app.tutor.evidence import build_resolver_query, evidence_for
from app.tutor.schemas import (
    LearningSessionState,
    ReportCategory,
    SessionCompletion,
    SessionStartResult,
)
from tests.tutor_fixtures import INNER_JOIN_WITH_EXAMPLE, result, start_request, topic


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def auth() -> dict[str, str]:
    return {"X-Internal-Key": get_settings().internal_api_key}


TUTOR_ROUTES = [
    "/api/v1/tutor/sessions/start",
    "/api/v1/tutor/sessions/step",
    "/api/v1/tutor/sessions/continue",
    "/api/v1/tutor/sessions/respond",
    "/api/v1/tutor/sessions/ask",
    "/api/v1/tutor/sessions/quick-action",
    "/api/v1/tutor/sessions/pause",
    "/api/v1/tutor/sessions/exit",
    "/api/v1/tutor/sessions/resume",
    "/api/v1/tutor/sessions/complete",
    "/api/v1/tutor/sessions/report",
]


def started_session():
    """A real session, produced by the session layer rather than by hand."""
    subject = topic(concepts=["join condition"])
    request = start_request(subject, minutes=15)
    evidence = evidence_for(
        build_resolver_query(subject.title), [result(INNER_JOIN_WITH_EXAMPLE)]
    )
    return subject, tutor_session.start_session(request, evidence)


# --- authentication ---------------------------------------------------------------


@pytest.mark.parametrize("path", TUTOR_ROUTES)
def test_every_tutor_route_requires_the_internal_key(client, path) -> None:
    """The frontend never calls this service. Nor does anything else."""
    response = client.post(path, json={})
    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_internal_key"


@pytest.mark.parametrize("path", TUTOR_ROUTES)
def test_a_wrong_key_is_rejected(client, path) -> None:
    response = client.post(path, json={}, headers={"X-Internal-Key": "wrong"})
    assert response.status_code == 401


# --- contract shape ---------------------------------------------------------------


def test_the_session_state_round_trips_through_json() -> None:
    """Laravel stores this and sends it back. If it cannot, resume is broken."""
    _, started = started_session()
    payload = started.session_state.model_dump(mode="json")

    restored = LearningSessionState.model_validate(payload)

    assert restored.session_uuid == started.session_state.session_uuid
    assert restored.state is started.session_state.state
    assert restored.plan is not None
    assert len(restored.plan.steps) == len(started.session_state.plan.steps)
    assert [s.uuid for s in restored.plan.steps] == [
        s.uuid for s in started.session_state.plan.steps
    ]
    assert restored.source_scope is started.session_state.source_scope


def test_a_resumed_state_from_json_continues_the_same_lesson() -> None:
    """The round trip has to preserve enough to carry on, not merely to parse."""
    subject, started = started_session()
    evidence = evidence_for(
        build_resolver_query(subject.title), [result(INNER_JOIN_WITH_EXAMPLE)]
    )
    state = started.session_state

    tutor_session.advance_passive_step(state, subject, evidence)
    tutor_session.pause_session(state)

    shipped = LearningSessionState.model_validate(state.model_dump(mode="json"))
    resumed = tutor_session.resume_session(shipped, subject, evidence)

    assert resumed.content is not None
    assert len(shipped.completed_step_uuids) == 1
    assert resumed.session_state.plan.uuid == state.plan.uuid


def test_the_start_result_serialises_with_everything_laravel_needs() -> None:
    _, started = started_session()
    payload = started.model_dump(mode="json")

    assert set(payload) >= {
        "session_state",
        "plan",
        "first_step",
        "blocked",
        "trace",
        "warnings",
    }
    assert payload["blocked"] is None
    assert payload["trace"]["pedagogy_version"]
    assert payload["trace"]["retrieval_trace_id"]

    restored = SessionStartResult.model_validate(payload)
    assert restored.plan.learning_objective == started.plan.learning_objective


def test_a_completion_serialises_without_a_score() -> None:
    subject, started = started_session()
    evidence = evidence_for(
        build_resolver_query(subject.title), [result(INNER_JOIN_WITH_EXAMPLE)]
    )
    completion = tutor_session.complete_session(started.session_state, evidence)
    payload = completion.model_dump(mode="json")

    assert SessionCompletion.model_validate(payload)
    assert "recommended_next_action" in payload
    assert not any("mastery" in key or "score" in key for key in payload)


# --- report -----------------------------------------------------------------------


def test_a_report_returns_the_trace_needed_to_investigate(client, auth) -> None:
    """A complaint about a wrong explanation is unusable without its context."""
    _, started = started_session()
    state = started.session_state

    response = client.post(
        "/api/v1/tutor/sessions/report",
        headers=auth,
        json={
            "session_state": state.model_dump(mode="json"),
            "category": ReportCategory.INCORRECT_EXPLANATION.value,
            "step_uuid": str(state.current_step_uuid),
            "note": "This does not match what the lecturer said.",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "incorrect_explanation"
    assert body["session_uuid"] == str(state.session_uuid)
    assert body["trace"]["retrieval_trace_id"]
    assert body["trace"]["course_map_version"] == 3
    assert body["trace"]["prompt_version"]


def test_a_report_is_not_stored_by_this_service(client, auth) -> None:
    """Laravel owns the record. Returning it twice must change nothing here."""
    _, started = started_session()
    payload = {
        "session_state": started.session_state.model_dump(mode="json"),
        "category": ReportCategory.BROKEN_CITATION.value,
    }

    first = client.post("/api/v1/tutor/sessions/report", headers=auth, json=payload)
    second = client.post("/api/v1/tutor/sessions/report", headers=auth, json=payload)

    assert first.status_code == second.status_code == 200
    assert first.json()["trace"] == second.json()["trace"]


# --- validation -------------------------------------------------------------------


def test_a_malformed_request_is_rejected_before_any_work(client, auth) -> None:
    response = client.post(
        "/api/v1/tutor/sessions/start",
        headers=auth,
        json={"student_uuid": "not-a-uuid"},
    )
    assert response.status_code == 422


def test_ask_ai_is_refused_on_the_quick_action_route(client, auth) -> None:
    """A free-form question needs a question, so it has its own endpoint."""
    _, started = started_session()
    response = client.post(
        "/api/v1/tutor/sessions/quick-action",
        headers=auth,
        json={
            "session_state": started.session_state.model_dump(mode="json"),
            "topic": {"title": "INNER JOIN"},
            "action": "ask_ai",
        },
    )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "use_ask_endpoint"


# --- job handler ------------------------------------------------------------------


def test_the_lesson_generation_job_rejects_a_missing_request() -> None:
    """A job with no payload fails fast and permanently rather than retrying."""
    from datetime import UTC, datetime

    from app.core.enums import JobState, JobType
    from app.core.schemas import JobStatus
    from app.jobs.handlers import handle_lesson_generation
    from app.jobs.worker import JobFailure

    job = JobStatus(
        job_uuid=uuid4(),
        job_type=JobType.LESSON_GENERATION,
        state=JobState.RUNNING,
        course_uuid=uuid4(),
        correlation_id="trace-1",
        payload={},
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )

    with pytest.raises(JobFailure) as raised:
        handle_lesson_generation(job)

    assert raised.value.code == "invalid_payload"
    assert raised.value.retryable is False


def test_the_lesson_generation_job_is_registered() -> None:
    from app.core.enums import JobType
    from app.jobs import handlers  # noqa: F401 - registers the handler
    from app.jobs.worker import get_handler

    assert get_handler(JobType.LESSON_GENERATION) is not None
