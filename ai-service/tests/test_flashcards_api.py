"""Flashcard endpoint contract and evaluation harness.

Two things here that the unit tests cannot see: that the routes are
authenticated like every other internal route, and that the request and
response shapes round-trip so a caller can send back what it was given.

The evaluation harness runs the whole fixture set through generation and
measures it. The point is not that the numbers are good; it is that they exist
and are computed the same way every time, so that when a model is wired into
card phrasing the regression shows up as a number moving rather than as a
student noticing.
"""

from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.evaluation.flashcards import (
    aggregate,
    evidence_is_never_strong,
    measure_card_health,
    measure_generation,
    measure_queue,
    measure_reviews,
)
from app.flashcards.generation import generate_for_topic
from app.flashcards.queue import build_queue
from app.flashcards.review import submit_review
from app.flashcards.schemas import (
    Flashcard,
    FlashcardReviewState,
    GenerationStatus,
    ReviewQueue,
    ReviewQueueRequest,
    ReviewRating,
    ReviewSubmission,
)
from app.main import app
from tests.flashcard_fixtures import (
    BASE_TIME,
    EVALUATION_SET,
    card,
    card_request,
    evidence_about,
    review_state,
)

FLASHCARD_ROUTES = [
    "/api/v1/flashcards/generate",
    "/api/v1/flashcards/personal",
    "/api/v1/flashcards/revalidate",
    "/api/v1/flashcards/assets",
    "/api/v1/flashcards/queue",
    "/api/v1/flashcards/reviews",
    "/api/v1/flashcards/reviews/session",
    "/api/v1/flashcards/reviews/resume",
    "/api/v1/flashcards/reviews/summary",
    "/api/v1/flashcards/states",
]


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def auth() -> dict[str, str]:
    return {"X-Internal-Key": get_settings().internal_api_key}


# --- authentication ---------------------------------------------------------------


@pytest.mark.parametrize("path", FLASHCARD_ROUTES)
def test_every_route_requires_the_internal_key(client, path) -> None:
    """The frontend never calls this service. Nor does anything else."""
    response = client.post(path, json={})
    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_internal_key"


def test_the_policy_route_requires_the_key_too(client) -> None:
    assert client.get("/api/v1/flashcards/policy").status_code == 401


def test_the_policy_route_reports_the_scheduler_in_force(client, auth) -> None:
    """A schedule must stay explainable after the parameters change."""
    body = client.get("/api/v1/flashcards/policy", headers=auth).json()

    assert body["scheduler_version"]
    assert body["policy_version"]
    assert 0 < body["requested_retention"] <= 1
    assert body["new_cards_per_session"] > 0
    assert body["maximum_interval_days"] > 0


# --- contract shape ---------------------------------------------------------------


def test_a_review_state_round_trips_through_json() -> None:
    """Laravel stores this and sends it back. If it cannot, nothing works."""
    state = review_state(uuid4(), interval_days=7.0, stability=7.0)
    outcome = submit_review(
        state,
        ReviewSubmission(
            card_uuid=state.card_uuid,
            rating=ReviewRating.GOOD,
            reviewed_at=BASE_TIME,
        ),
    )

    shipped = FlashcardReviewState.model_validate(
        outcome.state.model_dump(mode="json")
    )
    assert shipped.due_at == outcome.state.due_at
    assert shipped.stability == outcome.state.stability
    assert shipped.difficulty == outcome.state.difficulty
    assert shipped.applied_review_uuids == outcome.state.applied_review_uuids


def test_idempotency_survives_the_round_trip() -> None:
    """The replay guard is only useful if it comes back with the state."""
    state = review_state(uuid4(), interval_days=7.0, stability=7.0)
    submission = ReviewSubmission(
        card_uuid=state.card_uuid, rating=ReviewRating.GOOD, reviewed_at=BASE_TIME
    )

    first = submit_review(state, submission)
    shipped = FlashcardReviewState.model_validate(
        first.state.model_dump(mode="json")
    )
    retry = submit_review(shipped, submission)

    assert retry.duplicate is True
    assert retry.state.due_at == first.state.due_at


def test_a_card_round_trips_with_its_citations() -> None:
    evidence = evidence_about(*EVALUATION_SET[0][1:3][:1], *EVALUATION_SET[0][2])
    outcome = generate_for_topic(card_request("INNER JOIN"), evidence)
    assert outcome.cards

    for generated in outcome.cards:
        shipped = Flashcard.model_validate(generated.model_dump(mode="json"))
        assert shipped.source_refs == generated.source_refs
        assert shipped.provenance_type is generated.provenance_type
        assert shipped.origin_key == generated.origin_key


def test_the_queue_endpoint_needs_no_database(client, auth) -> None:
    """Cards and states arrive in the request; Laravel owns both."""
    subject = card()
    state = review_state(
        subject.uuid, due_at=BASE_TIME - timedelta(days=1), interval_days=7.0
    )
    response = client.post(
        "/api/v1/flashcards/queue",
        headers=auth,
        json={
            "student_uuid": str(uuid4()),
            "now": BASE_TIME.isoformat(),
            "cards": [subject.model_dump(mode="json")],
            "states": [state.model_dump(mode="json")],
            "available_minutes": 10,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["cards"]
    assert body["available_minutes"] == 10
    assert ReviewQueue.model_validate(body)


def test_a_review_submitted_over_http_is_idempotent(client, auth) -> None:
    subject = card()
    state = review_state(subject.uuid, interval_days=7.0, stability=7.0)
    submission = ReviewSubmission(
        card_uuid=subject.uuid, rating=ReviewRating.GOOD, reviewed_at=BASE_TIME
    )
    payload = {
        "state": state.model_dump(mode="json"),
        "submission": submission.model_dump(mode="json"),
        "card": subject.model_dump(mode="json"),
    }

    first = client.post("/api/v1/flashcards/reviews", headers=auth, json=payload)
    assert first.status_code == 200
    assert first.json()["duplicate"] is False

    payload["state"] = first.json()["state"]
    retry = client.post("/api/v1/flashcards/reviews", headers=auth, json=payload)

    assert retry.status_code == 200
    assert retry.json()["duplicate"] is True
    assert retry.json()["evidence_events"] == []


def test_a_personal_card_over_http_is_labelled(client, auth) -> None:
    response = client.post(
        "/api/v1/flashcards/personal",
        headers=auth,
        json={
            "student_uuid": str(uuid4()),
            "question": "My own mnemonic?",
            "answer": "Mine.",
        },
    )

    assert response.status_code == 200
    body = response.json()["card"]
    assert body["origin"] == "student_created"
    assert body["provenance_type"] == "student_created"


def test_a_malformed_request_is_rejected_before_any_work(client, auth) -> None:
    response = client.post(
        "/api/v1/flashcards/queue",
        headers=auth,
        json={"student_uuid": "not-a-uuid"},
    )
    assert response.status_code == 422


# --- job handler ------------------------------------------------------------------


def test_the_flashcard_job_is_registered() -> None:
    from app.core.enums import JobType
    from app.jobs import handlers  # noqa: F401 - registers the handler
    from app.jobs.worker import get_handler

    assert get_handler(JobType.FLASHCARD_GENERATION) is not None


def test_the_flashcard_job_rejects_a_missing_request() -> None:
    """A job with no payload fails fast and permanently rather than retrying."""
    from datetime import UTC, datetime

    from app.core.enums import JobState, JobType
    from app.core.schemas import JobStatus
    from app.jobs.handlers import handle_flashcard_generation
    from app.jobs.worker import JobFailure

    job = JobStatus(
        job_uuid=uuid4(),
        job_type=JobType.FLASHCARD_GENERATION,
        state=JobState.RUNNING,
        course_uuid=uuid4(),
        correlation_id="trace-1",
        payload={},
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )

    with pytest.raises(JobFailure) as raised:
        handle_flashcard_generation(job)

    assert raised.value.code == "invalid_payload"
    assert raised.value.retryable is False


# --- the evaluation harness -------------------------------------------------------


def run_evaluation_set():
    """Every fixture through generation, with its evidence kept for measuring."""
    runs = []
    for _name, title, sources, siblings in EVALUATION_SET:
        evidence = evidence_about(title, *sources)
        outcome = generate_for_topic(
            card_request(title, siblings=siblings), evidence
        )
        runs.append((outcome, evidence))
    return runs


def test_no_fixture_produces_an_unsupported_card() -> None:
    """The grounding invariant, as the number that will move first."""
    metrics = measure_generation(run_evaluation_set())

    assert metrics.unsupported_card_rate == 0.0
    assert metrics.uncited_card_rate == 0.0
    assert metrics.cards_accepted > 0


def test_the_evaluation_set_blocks_the_thin_material_and_teaches_the_rest() -> None:
    """A gate that blocks everything is not a gate, it is a broken product."""
    runs = run_evaluation_set()
    metrics = measure_generation(runs)

    assert metrics.topics_blocked >= 3
    assert metrics.topics_blocked < metrics.topics
    assert 0 < metrics.blocked_rate < 1
    assert metrics.mean_cards_per_topic > 0


def test_the_harness_reports_which_gate_did_the_work() -> None:
    """A shift in the rejection mix says something changed upstream."""
    metrics = measure_generation(run_evaluation_set())
    payload = metrics.as_dict()

    assert "rejection_reasons" in payload
    assert "blocked_statuses" in payload
    assert payload["acceptance_rate"] >= 0
    assert set(payload["blocked_statuses"]) <= {s.value for s in GenerationStatus}


def test_aggregating_reports_the_worst_case_not_just_the_mean() -> None:
    """A mean hides the one topic that invented something."""
    runs = [measure_generation(run_evaluation_set()) for _ in range(3)]
    summary = aggregate(runs)

    assert summary["runs"] == 3
    assert summary["worst_unsupported_card_rate"] == 0.0
    assert summary["worst_uncited_card_rate"] == 0.0
    assert summary["cards_accepted"] > 0


def test_the_harness_records_no_mastery() -> None:
    metrics = measure_generation(run_evaluation_set())
    for key in metrics.as_dict():
        assert "mastery" not in key
        assert "grade" not in key


def test_review_metrics_separate_delayed_retrieval_from_tapping() -> None:
    """The number that says whether anything durable happened."""
    subject = card()
    state = review_state(
        subject.uuid,
        interval_days=7.0,
        stability=7.0,
        last_reviewed_at=BASE_TIME - timedelta(days=7),
    )

    reviews = []
    events = []

    delayed = submit_review(
        state,
        ReviewSubmission(
            card_uuid=subject.uuid, rating=ReviewRating.GOOD, reviewed_at=BASE_TIME
        ),
        card=subject,
    )
    reviews.append(delayed.review)
    events.extend(delayed.evidence_events)

    immediate = submit_review(
        delayed.state,
        ReviewSubmission(
            card_uuid=subject.uuid,
            rating=ReviewRating.GOOD,
            reviewed_at=BASE_TIME + timedelta(minutes=3),
        ),
        card=subject,
    )
    reviews.append(immediate.review)
    events.extend(immediate.evidence_events)

    metrics = measure_reviews(reviews, events)

    assert metrics.reviews == 2
    assert metrics.delayed_successes == 1
    assert metrics.same_session_repeats == 1
    assert metrics.invalid_intervals == 0
    assert metrics.lapse_rate == 0.0
    assert evidence_is_never_strong(events)


def test_queue_metrics_report_whether_the_budget_held() -> None:
    pairs = []
    for index in range(20):
        subject = card(topic_title=f"Topic {index % 4}")
        pairs.append(
            (
                subject,
                review_state(
                    subject.uuid,
                    due_at=BASE_TIME - timedelta(days=1 + index),
                    interval_days=7.0,
                ),
            )
        )

    # Twenty factual cards is a little under seven minutes, so a five-minute
    # budget genuinely has to leave some behind.
    queue = build_queue(
        ReviewQueueRequest(
            student_uuid=uuid4(),
            now=BASE_TIME,
            cards=[c for c, _ in pairs],
            states=[s for _, s in pairs],
            available_minutes=5,
        )
    )
    measured = measure_queue(queue)

    assert measured["fits_budget"] is True
    assert measured["deferred"] > 0
    assert measured["cards"] > 0
    assert measured["cards"] + measured["deferred"] == 20
    assert 0 <= measured["overdue_share"] <= 1

    # With room for all of them, nothing is deferred.
    roomy = measure_queue(
        build_queue(
            ReviewQueueRequest(
                student_uuid=uuid4(),
                now=BASE_TIME,
                cards=[c for c, _ in pairs],
                states=[s for _, s in pairs],
                available_minutes=30,
            )
        )
    )
    assert roomy["deferred"] == 0
    assert roomy["fits_budget"] is True


def test_card_health_reports_the_stale_share() -> None:
    """The number that says whether the lifecycle is being called."""
    from app.flashcards.schemas import CardStatus

    cards = [card() for _ in range(6)]
    cards += [card(status=CardStatus.STALE) for _ in range(2)]
    health = measure_card_health(cards)

    assert health["cards"] == 8
    assert health["stale_share"] == pytest.approx(0.25)
    assert health["active_share"] == pytest.approx(0.75)
