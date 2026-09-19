"""Exam preparation endpoints, the quality harness, and a run-in simulation.

The simulation matters more here than the unit tests. Individual rules can each
be right while the system as a whole behaves absurdly over a term - emphasis
that never shifts, a state that flickers weekly, an estimate that rises because
the exam got closer. Walking a course from thirty days out to the morning of the
paper is the only way to see that.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.evaluation.revision import (
    measure_mocks,
    measure_readiness,
    measure_revision,
    mode_evidence_is_distinguished,
    no_fabricated_readiness,
    no_grade_prediction,
    readiness_oscillation_rate,
    stage_progression_is_monotonic,
)
from app.main import app
from app.revision import blueprint
from app.revision.schemas import (
    ExamReadinessSnapshot,
    MockExamBlueprint,
    MockMode,
    ReadinessState,
    RevisionStage,
)
from app.revision.service import readiness, revision_policy
from tests.mastery_fixtures import COURSE, STUDENT
from tests.revision_fixtures import (
    EXAM_TOPICS,
    NOW,
    TITLES,
    context,
    full_coverage,
    half_assessed_course,
    mixed_course,
    mock_result,
    partial_coverage,
    recall_only_course,
    stale_course,
    thin_coverage,
    unassessed_topic,
    well_prepared_course,
)

REVISION_ROUTES = [
    "/api/v1/revision/policy",
    "/api/v1/revision/plan",
    "/api/v1/revision/readiness",
    "/api/v1/revision/mocks/blueprint",
    "/api/v1/revision/mocks/start",
    "/api/v1/revision/mocks/answers",
    "/api/v1/revision/mocks/resume",
    "/api/v1/revision/mocks/submit",
]


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def auth() -> dict[str, str]:
    return {"X-Internal-Key": get_settings().internal_api_key}


# --- authentication ---------------------------------------------------------------


@pytest.mark.parametrize("path", REVISION_ROUTES)
def test_every_route_requires_the_internal_key(client, path) -> None:
    """The frontend never calls this service. Nor does anything else."""
    response = client.post(path, json={})

    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_internal_key"


def test_the_config_route_requires_the_key_too(client) -> None:
    assert client.get("/api/v1/revision/policy/config").status_code == 401


def test_the_config_route_reports_the_rules_in_force(client, auth) -> None:
    body = client.get("/api/v1/revision/policy/config", headers=auth).json()

    assert body["readiness_policy_version"]
    assert body["component_weight_version"]
    assert body["readiness_states"][0] == "not_enough_evidence"
    assert body["final_preparation_starts_days"] < body["revision_starts_days"]
    assert sum(body["component_weights"].values()) == pytest.approx(1.0, abs=0.01)


# --- contract shape ---------------------------------------------------------------


def test_no_endpoint_can_produce_a_schedule(client, auth) -> None:
    """There is one planning engine and it is Phase 4's."""
    paths = [p for p in app.openapi()["paths"] if "revision" in p]

    for path in paths:
        assert "mission" not in path
        assert "schedule" not in path


def test_a_readiness_snapshot_round_trips_through_json() -> None:
    """Laravel stores this and sends it back for hysteresis to work."""
    original = readiness(context(coverage=full_coverage()), mixed_course(), now=NOW)

    shipped = ExamReadinessSnapshot.model_validate(original.model_dump(mode="json"))

    assert shipped.state is original.state
    assert shipped.internal_score == original.internal_score
    assert shipped.confidence is original.confidence
    assert shipped.evidence_snapshot_hash == original.evidence_snapshot_hash


def test_a_blueprint_round_trips_through_json() -> None:
    built, _ = blueprint.build(
        COURSE, STUDENT, EXAM_TOPICS, full_coverage(), question_count=20
    )

    shipped = MockExamBlueprint.model_validate(built.model_dump(mode="json"))

    assert shipped.question_count == built.question_count
    assert shipped.topic_weights == built.topic_weights
    assert shipped.scope_coverage == built.scope_coverage


def test_readiness_over_http_returns_components_and_missing_evidence(
    client, auth
) -> None:
    ctx = context(coverage=partial_coverage())
    response = client.post(
        "/api/v1/revision/readiness",
        headers=auth,
        json={
            "context": ctx.model_dump(mode="json"),
            "snapshots": [s.model_dump(mode="json") for s in mixed_course()],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["state"] in {s.value for s in ReadinessState}
    assert body["components"]["evidence_coverage"] is not None
    assert body["missing_evidence"]


def test_a_course_with_no_evidence_is_a_200_not_an_error(client, auth) -> None:
    """A real state of somebody's course, not a failure."""
    empty = [
        unassessed_topic(uuid, title)
        for uuid, title in zip(EXAM_TOPICS, TITLES, strict=True)
    ]
    response = client.post(
        "/api/v1/revision/readiness",
        headers=auth,
        json={
            "context": context(coverage=full_coverage()).model_dump(mode="json"),
            "snapshots": [s.model_dump(mode="json") for s in empty],
        },
    )

    assert response.status_code == 200
    assert response.json()["state"] == "not_enough_evidence"
    assert response.json()["display_score"] is None


def test_a_blocked_mock_over_http_says_why(client, auth) -> None:
    response = client.post(
        "/api/v1/revision/mocks/blueprint",
        headers=auth,
        json={
            "course_uuid": str(COURSE),
            "student_uuid": str(STUDENT),
            "topic_uuids": [str(u) for u in EXAM_TOPICS],
            "coverage_by_topic": {str(k): v for k, v in thin_coverage().items()},
        },
    )

    body = response.json()
    assert body["blueprint"] is None
    assert body["eligibility"]["eligible"] is False
    assert body["eligibility"]["reason"] == "insufficient_source_coverage"


def test_a_malformed_request_is_rejected_before_any_work(client, auth) -> None:
    response = client.post(
        "/api/v1/revision/readiness",
        headers=auth,
        json={"context": {"course_uuid": "not-a-uuid"}},
    )
    assert response.status_code == 422


# --- the quality harness ----------------------------------------------------------


def population() -> list[ExamReadinessSnapshot]:
    """A spread of courses, covering every readiness state."""
    empty = [
        unassessed_topic(uuid, title)
        for uuid, title in zip(EXAM_TOPICS, TITLES, strict=True)
    ]
    return [
        readiness(
            context(coverage=full_coverage()),
            well_prepared_course(),
            mocks=[mock_result(share=0.85)],
            now=NOW,
        ),
        readiness(context(coverage=full_coverage()), half_assessed_course(), now=NOW),
        readiness(context(coverage=partial_coverage()), mixed_course(), now=NOW),
        readiness(context(coverage=full_coverage()), recall_only_course(), now=NOW),
        readiness(context(coverage=full_coverage()), stale_course(), now=NOW),
        readiness(context(coverage=full_coverage()), empty, now=NOW),
    ]


def test_the_metrics_cover_the_whole_population() -> None:
    metrics = measure_readiness(population()).as_dict()

    assert metrics["courses"] == 6
    assert metrics["state_distribution"]
    assert 0.0 <= metrics["not_enough_evidence_rate"] <= 1.0


def test_no_course_shows_a_readiness_number_it_has_not_earned() -> None:
    """The one metric with a fixed target.

    A percentage over a course nobody has been assessed on is the most
    misleading thing this phase could output, and would look like a good one.
    """
    snapshots = population()

    assert no_fabricated_readiness(snapshots)
    assert measure_readiness(snapshots).fabricated_readiness_count == 0


def test_nothing_in_a_readiness_snapshot_reads_as_a_grade_prediction() -> None:
    assert no_grade_prediction(population())


def test_missing_evidence_is_reported_rather_than_hidden() -> None:
    metrics = measure_readiness(population())

    assert metrics.courses_with_missing_evidence > 0
    assert metrics.total_missing_evidence > metrics.courses_with_missing_evidence


def test_every_readiness_state_is_reachable() -> None:
    """Guards against a model that has collapsed to two or three states."""
    states = {s.state for s in population()}

    assert ReadinessState.NOT_ENOUGH_EVIDENCE in states
    assert ReadinessState.STRONG in states
    assert len(states) >= 3


def test_the_mock_pipeline_metrics_distinguish_blocked_from_reduced() -> None:
    blueprints = []
    problems = []
    for coverage in (full_coverage(), partial_coverage(), thin_coverage()):
        built, _ = blueprint.build(
            COURSE, STUDENT, EXAM_TOPICS, coverage,
            question_count=16, accept_reduced_scope=True,
        )
        blueprints.append(built)
        problems.append(len(blueprint.validate(built)) if built else 0)

    metrics = measure_mocks(blueprints, problems_by_blueprint=problems)

    assert metrics.requested == 3
    assert metrics.eligible == 2
    assert metrics.blocked == 1
    assert metrics.reduced_scope == 1
    assert metrics.blueprint_problems == 0
    assert 0.0 < metrics.mock_scope_shortfall_rate <= 1.0


def test_guided_mock_evidence_stays_distinguishable() -> None:
    results = [
        mock_result(mode=MockMode.TIMED),
        mock_result(mode=MockMode.GUIDED),
        mock_result(mode=MockMode.UNTIMED),
    ]

    assert mode_evidence_is_distinguished(results)
    metrics = measure_mocks([], results=results)
    assert set(metrics.mode_distribution) == {"timed", "guided", "untimed"}


def test_the_revision_metrics_report_blocked_topics() -> None:
    policies = [
        revision_policy(context(coverage=partial_coverage()), mixed_course(), now=NOW),
        revision_policy(context(coverage=full_coverage()), mixed_course(), now=NOW),
    ]

    metrics = measure_revision(policies, topic_counts=[4, 4])

    assert metrics.blocked_topics == 2
    assert metrics.blocked_topic_rate == 0.25
    assert metrics.signal_distribution


def test_the_metrics_record_no_student_answers() -> None:
    reported = str(measure_readiness(population()).as_dict())

    for leak in ("answer", "prompt", "response_body", "text"):
        assert leak not in reported


# --- the run-in simulation --------------------------------------------------------


def run_in(days: list[int], snapshots, coverage) -> list:
    """Walk one course from far out to the morning of the paper."""
    return [
        revision_policy(
            context(days_to_exam=d, coverage=coverage), snapshots, now=NOW
        )
        for d in days
    ]


def test_emphasis_rises_as_the_exam_approaches_and_never_falls_back() -> None:
    """A course that dropped back to normal with the date unchanged would mean
    the horizon was remembered rather than recomputed."""
    policies = run_in([30, 21, 14, 7, 3, 1], mixed_course(), full_coverage())
    stages = [p.stage for p in policies]

    assert stages[0] is RevisionStage.NORMAL
    assert stages[-1] is RevisionStage.FINAL_PREPARATION
    assert stage_progression_is_monotonic(stages)


def test_timed_practice_only_appears_in_final_preparation() -> None:
    from app.mastery.schemas import SignalType

    policies = run_in([30, 14, 3], mixed_course(), full_coverage())
    types = [{s.signal_type for s in p.signals} for p in policies]

    assert SignalType.TIMED_PRACTICE not in types[0]
    assert SignalType.TIMED_PRACTICE not in types[1]
    assert SignalType.TIMED_PRACTICE in types[2]


def test_readiness_does_not_move_merely_because_the_exam_got_closer() -> None:
    """The estimate is about the evidence. The date changes the emphasis, not
    what the student knows."""
    far = readiness(
        context(days_to_exam=30, coverage=full_coverage()), mixed_course(), now=NOW
    )
    near = readiness(
        context(days_to_exam=2, coverage=full_coverage()), mixed_course(), now=NOW
    )

    assert far.internal_score == near.internal_score
    assert far.state is near.state


def test_readiness_does_not_oscillate_across_a_run_in() -> None:
    """A student watching Developing to Moderate to Developing learns the label
    means nothing."""
    history = []
    previous = None
    for days in (30, 21, 14, 10, 7, 5, 3, 2, 1):
        snapshot = readiness(
            context(days_to_exam=days, coverage=full_coverage()),
            mixed_course(),
            previous=previous,
            now=NOW,
        )
        history.append(snapshot)
        previous = snapshot

    assert readiness_oscillation_rate(history) == 0.0


def test_readiness_improves_as_evidence_arrives() -> None:
    """The simulation that matters: the estimate should respond to work."""
    ctx = context(days_to_exam=14, coverage=full_coverage())

    start = readiness(ctx, half_assessed_course(), now=NOW)
    later = readiness(ctx, mixed_course(), now=NOW)
    finished = readiness(
        ctx, well_prepared_course(), mocks=[mock_result(share=0.85)], now=NOW
    )

    assert start.components.evidence_coverage < finished.components.evidence_coverage
    assert finished.state.rank >= later.state.rank
    assert finished.confidence.rank > start.confidence.rank


def test_a_past_exam_ends_the_run_in() -> None:
    policies = run_in([3, 1, 0, -1], mixed_course(), full_coverage())

    assert policies[-1].stage is RevisionStage.PAST
    assert policies[-1].signals == []
