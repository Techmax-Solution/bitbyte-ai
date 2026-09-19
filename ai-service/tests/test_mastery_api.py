"""Mastery endpoint contract and quality harness.

Three things the unit tests cannot see: that the routes are authenticated like
every other internal route, that the shapes round-trip so Laravel can send back
what it was given, and that the quality numbers are computed the same way every
time.

The harness matters more here than elsewhere in the product. A mastery estimate
cannot be checked by looking at it - nobody reading "Secure" can tell whether it
rested on twelve varied successes or one lucky click - so the properties that
make it trustworthy are measured rather than inspected, and the measurements are
asserted here.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.evaluation.mastery import (
    confidence_calibration,
    evidence_exclusion_report,
    measure_distribution,
    measure_stability,
    no_estimate_without_evidence,
    no_passive_activity_became_mastery,
    spike_resistance,
)
from app.main import app
from app.mastery.engine import estimate
from app.mastery.schemas import (
    Confidence,
    MasteryState,
    TopicMasterySnapshot,
)
from app.mastery.service import TopicContext, recalculate
from tests.mastery_fixtures import (
    BASE_TIME,
    COURSE,
    STUDENT,
    TOPIC,
    flashcard_event,
    inner_join_only,
    normalised,
    passive_event,
    quiz_event,
    rapid_easy_success,
    repeated_misconception,
    spaced_varied_success,
    sustained_mastery,
)

MASTERY_ROUTES = [
    "/api/v1/mastery/topics/recalculate",
    "/api/v1/mastery/rebuild",
    "/api/v1/mastery/courses/summary",
    "/api/v1/mastery/topics/explain",
    "/api/v1/mastery/signals",
]


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def auth() -> dict[str, str]:
    return {"X-Internal-Key": get_settings().internal_api_key}


def snapshot_of(evidence, **kwargs) -> TopicMasterySnapshot:
    kwargs.setdefault("now", BASE_TIME)
    return estimate(evidence, TOPIC, STUDENT, COURSE, **kwargs)


# --- authentication ---------------------------------------------------------------


@pytest.mark.parametrize("path", MASTERY_ROUTES)
def test_every_route_requires_the_internal_key(client, path) -> None:
    """The frontend never calls this service. Nor does anything else."""
    response = client.post(path, json={})

    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_internal_key"


def test_the_policy_route_requires_the_key_too(client) -> None:
    assert client.get("/api/v1/mastery/policy").status_code == 401


def test_the_policy_route_reports_the_rules_in_force(client, auth) -> None:
    """"Why was I Secure in March" has to be answerable against March's rules."""
    body = client.get("/api/v1/mastery/policy", headers=auth).json()

    assert body["mastery_policy_version"]
    assert body["weight_config_version"]
    assert body["recency_policy_version"]
    assert body["confidence_policy_version"]
    assert body["states"][0] == "not_enough_evidence"
    assert body["thresholds"]["secure_stay"] < body["thresholds"]["secure_enter"]
    assert body["strong_requires_application"] is True


# --- contract shape ---------------------------------------------------------------


def test_a_snapshot_round_trips_through_json() -> None:
    """Laravel stores this and sends it back. If it cannot, nothing works."""
    original = snapshot_of(sustained_mastery())

    shipped = TopicMasterySnapshot.model_validate(original.model_dump(mode="json"))

    assert shipped.state is original.state
    assert shipped.internal_score == original.internal_score
    assert shipped.confidence is original.confidence
    assert shipped.evidence_snapshot_hash == original.evidence_snapshot_hash
    assert len(shipped.contributions) == len(original.contributions)


def test_recalculating_over_http_returns_the_estimate_and_its_reasons(
    client, auth
) -> None:
    events = [
        quiz_event(correct=True, days_ago=d, skill_type="application")
        for d in (8, 5, 2)
    ]
    response = client.post(
        "/api/v1/mastery/topics/recalculate",
        headers=auth,
        json={
            "student_uuid": str(STUDENT),
            "context": {
                "topic_uuid": str(TOPIC),
                "title": "SQL Joins",
                "course_uuid": str(COURSE),
            },
            "events": [event.model_dump(mode="json") for event in events],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["snapshot"]["state"] in {state.value for state in MasteryState}
    assert body["snapshot"]["reason_codes"]
    assert body["explanation"]["summary"]
    assert "signals" in body


def test_a_topic_with_no_evidence_is_a_200_not_an_error(client, auth) -> None:
    """A real state of somebody's course, not a failure."""
    response = client.post(
        "/api/v1/mastery/topics/recalculate",
        headers=auth,
        json={
            "student_uuid": str(STUDENT),
            "context": {"topic_uuid": str(TOPIC), "title": "SQL Joins"},
            "events": [],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["snapshot"]["state"] == "not_enough_evidence"
    assert body["snapshot"]["display_score"] is None


def test_the_endpoints_need_no_database(client, auth) -> None:
    """Evidence arrives in the request; Laravel owns it."""
    response = client.post(
        "/api/v1/mastery/courses/summary",
        headers=auth,
        json={
            "course_uuid": str(COURSE),
            "course_title": "Database Systems",
            "snapshots": [
                snapshot_of(sustained_mastery()).model_dump(mode="json"),
                snapshot_of([]).model_dump(mode="json"),
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["strong_count"] == 1
    assert body["not_enough_evidence_count"] == 1
    assert body["evidence_coverage"] == 0.5


def test_explaining_a_snapshot_over_http_uses_its_reason_codes(
    client, auth
) -> None:
    snapshot = snapshot_of(rapid_easy_success())

    response = client.post(
        "/api/v1/mastery/topics/explain",
        headers=auth,
        json={"snapshot": snapshot.model_dump(mode="json")},
    )

    body = response.json()
    assert body["summary"]
    assert set(body["reason_codes"]) <= {
        code.value for code in snapshot.reason_codes
    }


def test_a_malformed_request_is_rejected_before_any_work(client, auth) -> None:
    response = client.post(
        "/api/v1/mastery/topics/recalculate",
        headers=auth,
        json={"student_uuid": "not-a-uuid"},
    )
    assert response.status_code == 422


def test_no_endpoint_can_produce_a_plan(client, auth) -> None:
    """There is exactly one planning engine and it is Phase 4's.

    Asserted on the surface rather than trusted, because "signals only" is the
    kind of boundary that erodes one convenient endpoint at a time.
    """
    paths = [path for path in app.openapi()["paths"] if "mastery" in path]

    for path in paths:
        assert "mission" not in path
        assert "plan" not in path


# --- the quality harness ----------------------------------------------------------


def population() -> list[TopicMasterySnapshot]:
    """A spread of students and topics, covering every state."""
    return [
        snapshot_of(sustained_mastery()),
        snapshot_of(spaced_varied_success()),
        snapshot_of(rapid_easy_success()),
        snapshot_of(repeated_misconception()),
        snapshot_of(inner_join_only(), expected_subskills=["INNER JOIN", "LEFT JOIN"]),
        snapshot_of(normalised(flashcard_event(rating="easy"))),
        snapshot_of([]),
        snapshot_of(normalised(passive_event(), passive_event())),
    ]


def test_the_distribution_metrics_cover_the_whole_population() -> None:
    metrics = measure_distribution(population()).as_dict()

    assert metrics["topics"] == 8
    assert metrics["state_distribution"]
    assert 0.0 <= metrics["not_enough_evidence_rate"] <= 1.0
    assert metrics["scored_topics"] < metrics["topics"]


def test_no_passive_activity_ever_became_mastery() -> None:
    """The product's central rule, measured rather than assumed."""
    assert no_passive_activity_became_mastery(population())


def test_no_topic_shows_a_number_it_has_not_earned() -> None:
    """The single most damaging thing this model could display is 0% for a
    topic nobody has been asked about."""
    assert no_estimate_without_evidence(population())


def test_confidence_is_never_high_on_thin_evidence() -> None:
    """High confidence is a claim about how much evidence there is.

    If this ever fires, the two axes have collapsed into one.
    """
    calibration = confidence_calibration(population())

    assert calibration["high_confidence_on_thin_evidence"] == 0


def test_confidence_and_mastery_have_not_merged_into_one_axis() -> None:
    """Richer evidence should mean higher confidence on average.

    Checked as a trend rather than a correlation, because the specific failure
    that matters is being sure about very little.
    """
    calibration = confidence_calibration(population())
    means = calibration["mean_events_by_confidence"]

    if "high" in means and "low" in means:
        assert means["high"] > means["low"]


def test_one_extra_answer_cannot_swing_a_well_evidenced_topic() -> None:
    """Spike resistance.

    A large movement here means the model is last-answer-wins wearing a
    weighted average, and months of evidence can be undone by a bad morning.
    """
    history = sustained_mastery()
    before = snapshot_of(history)
    after = snapshot_of(
        [*history, *normalised(quiz_event(correct=False, days_ago=0))]
    )

    assert spike_resistance(before, after) < 0.15
    assert after.state is not MasteryState.EMERGING


def test_the_model_does_not_oscillate_across_a_run_of_answers() -> None:
    """A student watching Developing to Secure to Developing learns the label
    means nothing. Hysteresis exists to prevent it, and tuning hysteresis away
    would not otherwise be noticed."""
    context = TopicContext(topic_uuid=TOPIC, title="SQL Joins", course_uuid=COURSE)
    events: list = []
    changes = []
    previous = None

    for day, correct in enumerate(
        [True, True, False, True, True, False, True, True, True], start=1
    ):
        events.append(
            quiz_event(correct=correct, days_ago=20 - day, skill_type="application")
        )
        result = recalculate(
            events,
            TopicContext(
                topic_uuid=context.topic_uuid,
                title=context.title,
                course_uuid=context.course_uuid,
                previous_snapshot=previous,
            ),
            STUDENT,
            now=BASE_TIME,
        )
        if result.change is not None:
            changes.append(result.change)
        previous = result.snapshot

    stability = measure_stability(changes)

    assert stability.oscillation_rate == 0.0
    assert stability.largest_single_step <= 2


def test_excluded_evidence_is_reported_with_a_reason() -> None:
    """Exclusions climbing says something changed upstream, and says it before
    a student notices their progress stopped moving."""
    snapshot = snapshot_of(
        normalised(
            quiz_event(correct=True, days_ago=3),
            quiz_event(correct=True, days_ago=2, validity="invalid"),
            quiz_event(correct=True, days_ago=1, source_quality="unusable"),
        )
    )

    report = evidence_exclusion_report([snapshot])

    assert report
    assert sum(report.values()) == 2


def test_the_metrics_record_no_student_answers() -> None:
    """A metrics table is where a private answer gets kept for years by
    accident."""
    reported = str(measure_distribution(population()).as_dict())
    reported += str(confidence_calibration(population()))

    for leak in ("answer", "text", "prompt", "response_body"):
        assert leak not in reported


def test_a_high_not_enough_evidence_rate_is_reported_not_hidden() -> None:
    """It describes a course nobody has been assessed on.

    The correct response is to ask questions, not to lower the evidence floor
    until the number improves.
    """
    unassessed = [snapshot_of([]) for _ in range(5)]

    metrics = measure_distribution(unassessed)

    assert metrics.not_enough_evidence_rate == 1.0
    assert metrics.scored_topics == 0


def test_every_state_is_reachable_across_the_population() -> None:
    """Guards against a model that has quietly collapsed to two or three
    states, which would look fine in any single test."""
    states = {snapshot.state for snapshot in population()}

    assert MasteryState.NOT_ENOUGH_EVIDENCE in states
    assert MasteryState.DEVELOPING in states
    assert MasteryState.STRONG in states
    assert len(states) >= 4


def test_confidence_spans_more_than_one_band() -> None:
    confidences = {snapshot.confidence for snapshot in population()}

    assert len(confidences) >= 2
    assert Confidence.HIGH in confidences
