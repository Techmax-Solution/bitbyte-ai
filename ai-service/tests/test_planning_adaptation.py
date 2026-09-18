"""When the week does not go to plan.

Partial sessions, missed days, moved exams, reduced availability, and the
service surface that carries all of it. The rule under test throughout is that
the plan bends and the student's time does not — nothing accumulates, and
nothing the student already did is taken away from them.
"""

from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.planning.activities import generate_candidates
from app.planning.diff import diff_plans
from app.planning.explain import explain_activity
from app.planning.mission import compose
from app.planning.plan import build_plan, snapshot_hash
from app.planning.policy import get_policy
from app.planning.recovery import (
    apply_skip,
    can_reschedule_to,
    recover,
    remaining_after_partial,
)
from app.planning.schemas import (
    Assessment,
    CourseSnapshot,
    DayAvailability,
    PlanChangeReason,
    PlanningSnapshot,
    SkippedActivity,
    SkipReason,
    StudentAvailability,
    TopicSnapshot,
)

MONDAY = date(2026, 9, 21)
WEDNESDAY = MONDAY + timedelta(days=2)
AUTH = {"X-Internal-Key": get_settings().internal_api_key}
STUDENT = uuid4()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def topic(title: str, sequence: int = 0, coverage: str = "adequate", **kwargs):
    return TopicSnapshot(
        uuid=uuid4(), title=title, sequence=sequence, coverage_status=coverage, **kwargs
    )


def course(title: str, topics=None, exam_in_days=None, **kwargs) -> CourseSnapshot:
    assessments = []
    if exam_in_days is not None:
        assessments.append(
            Assessment(
                uuid=uuid4(),
                title=f"{title} exam",
                on_date=MONDAY + timedelta(days=exam_in_days),
            )
        )
    return CourseSnapshot(
        uuid=uuid4(),
        title=title,
        map_confirmed=True,
        topics=topics if topics is not None else [topic(f"{title} topic")],
        assessments=assessments,
        **kwargs,
    )


def snapshot(courses, minutes: int = 120, **kwargs) -> PlanningSnapshot:
    return PlanningSnapshot(
        student_uuid=STUDENT,
        timezone="Africa/Accra",
        for_date=MONDAY,
        availability=StudentAvailability(
            weekly=[DayAvailability(weekday=d, minutes=minutes) for d in (0, 2, 4)]
        ),
        courses=courses,
        **kwargs,
    )


def planning_job(payload: dict):
    """A student-level job record.

    `course_uuid` is absent: study planning spans every course a student takes,
    so there is no one course to name.
    """
    from app.core.enums import JobState, JobType
    from app.core.schemas import JobStatus

    now = datetime.now(UTC)
    return JobStatus(
        job_uuid=uuid4(),
        job_type=JobType.STUDY_PLAN_GENERATION,
        state=JobState.RUNNING,
        correlation_id=str(uuid4()),
        payload=payload,
        created_at=now,
        updated_at=now,
    )


def mission_for(snap, on_date=MONDAY):
    return compose(snap, generate_candidates(snap, on_date), on_date)


# --- TEST 7: partial completion ----------------------------------------------------


def test_finished_work_stays_finished() -> None:
    """Regenerating the whole mission would discard a real record of effort.

    It is also the quickest way to teach someone that finishing things here
    does not count.
    """
    snap = snapshot([course(f"Course {i}", exam_in_days=8 + i) for i in range(3)])
    mission = mission_for(snap)
    assert len(mission.activities) >= 2

    done = {mission.activities[0].uuid, mission.activities[1].uuid}
    remaining = remaining_after_partial(mission, done)

    assert all(a.uuid not in done for a in remaining)
    assert len(remaining) == len(mission.activities) - 2


def test_only_the_unfinished_part_is_reconsidered() -> None:
    snap = snapshot([course("Databases", exam_in_days=10)])
    mission = mission_for(snap)
    unfinished = remaining_after_partial(mission, {mission.activities[0].uuid})

    outcome = recover(snap, unfinished, WEDNESDAY)

    assert mission.activities[0].uuid not in [
        a.uuid for a in outcome.still_relevant + outcome.deferred
    ]


# --- TEST 6 and 18: nothing accumulates --------------------------------------------


def test_carried_work_never_exceeds_the_next_session() -> None:
    """The guilt backlog, prevented at its source.

    A missed Monday becoming a 240-minute Wednesday makes the plan an
    accusation rather than a tool, and the only rational response to a list
    growing faster than anyone could work through it is to stop opening it.
    """
    snap = snapshot([course(f"Course {i}", exam_in_days=6) for i in range(6)])
    everything = generate_candidates(snap, MONDAY)

    outcome = recover(snap, everything, WEDNESDAY)
    usable, _ = get_policy().capacity.usable_minutes(120)

    assert sum(a.estimated_minutes for a in outcome.still_relevant) <= usable
    assert outcome.deferred


def test_deferred_work_is_reported_not_hidden() -> None:
    snap = snapshot([course(f"Course {i}", exam_in_days=5) for i in range(6)])

    outcome = recover(snap, generate_candidates(snap, MONDAY), WEDNESDAY)

    assert outcome.deferred_minutes > 0
    assert "rebalanced" in outcome.summary


def test_recovery_language_describes_the_plan_not_the_student() -> None:
    """A missed session is as likely to mean illness or a shift at work."""
    snap = snapshot([course(f"Course {i}", exam_in_days=5) for i in range(6)])

    summary = recover(snap, generate_candidates(snap, MONDAY), WEDNESDAY).summary

    for accusation in ("failed", "behind", "lazy", "should have", "catch up"):
        assert accusation not in summary.lower()


def test_a_capacity_shortfall_is_declared() -> None:
    """Pretending everything fits is the comfortable lie."""
    heavy = [
        course(
            f"Course {i}",
            [topic(f"T{j}", sequence=j) for j in range(8)],
            exam_in_days=5,
        )
        for i in range(5)
    ]

    plan = build_plan(snapshot(heavy, minutes=45))

    assert plan.capacity.has_shortfall
    assert any("capacity_shortfall" in w for w in plan.warnings)


# --- skips ------------------------------------------------------------------------


def test_already_knowing_something_removes_it() -> None:
    """The student is the authority here; re-offering it says otherwise."""
    assert apply_skip(None, SkipReason.ALREADY_KNOW_THIS) == "drop"


def test_running_out_of_time_defers_rather_than_removes() -> None:
    assert apply_skip(None, SkipReason.NOT_ENOUGH_TIME) == "defer"


def test_needing_material_is_routed_to_material() -> None:
    assert apply_skip(None, SkipReason.NEED_MATERIAL) == "needs_material"


def test_an_unexplained_skip_defers() -> None:
    assert apply_skip(None, None) == "defer"


def test_dismissed_work_is_not_carried_forward() -> None:
    known = topic("Already known")
    snap = snapshot(
        [course("Databases", [known], exam_in_days=10)],
        skipped=[
            SkippedActivity(
                activity_uuid=uuid4(),
                course_uuid=uuid4(),
                topic_uuid=known.uuid,
                activity_type="learn_new_topic",
                skipped_on=MONDAY,
                reason=SkipReason.ALREADY_KNOW_THIS,
            )
        ],
    )

    outcome = recover(snap, generate_candidates(snap, MONDAY), WEDNESDAY)

    assert known.uuid in [a.topic_uuid for a in outcome.dropped]


# --- rescheduling -----------------------------------------------------------------


def test_work_cannot_move_onto_a_day_with_no_study_time() -> None:
    snap = snapshot([course("Databases", exam_in_days=10)])
    activity = generate_candidates(snap, MONDAY)[0]
    tuesday = MONDAY + timedelta(days=1)

    allowed, reason = can_reschedule_to(snap, activity, tuesday)

    assert not allowed
    assert reason == "no_study_time_on_that_day"


def test_work_cannot_move_onto_a_day_that_is_already_full() -> None:
    """The move that quietly recreates the backlog, one day at a time."""
    snap = snapshot([course("Databases", exam_in_days=10)])
    activity = generate_candidates(snap, MONDAY)[0]

    allowed, reason = can_reschedule_to(
        snap, activity, WEDNESDAY, already_planned_minutes=110
    )

    assert not allowed
    assert reason == "not_enough_time_left_that_day"


def test_work_can_move_onto_a_day_with_room() -> None:
    snap = snapshot([course("Databases", exam_in_days=10)])
    activity = generate_candidates(snap, MONDAY)[0]

    allowed, _ = can_reschedule_to(snap, activity, WEDNESDAY)

    assert allowed


# --- TEST 9: exam date changes -----------------------------------------------------


def test_moving_an_exam_closer_raises_its_priority() -> None:
    def plan_with(days: int):
        subject = topic("SQL Joins")
        return build_plan(snapshot([course("Databases", [subject], exam_in_days=days)]))

    distant = plan_with(30).today_mission.activities[0]
    near = plan_with(7).today_mission.activities[0]

    assert near.priority > distant.priority


def test_a_changed_exam_date_is_recorded_as_the_reason() -> None:
    subject = topic("SQL Joins")
    far = course("Databases", [subject], exam_in_days=40)
    close = CourseSnapshot(
        uuid=far.uuid,
        title=far.title,
        map_confirmed=True,
        topics=[subject],
        assessments=[
            Assessment(
                uuid=far.assessments[0].uuid,
                title="Databases exam",
                on_date=MONDAY + timedelta(days=7),
            )
        ],
    )

    changes = diff_plans(build_plan(snapshot([far])), build_plan(snapshot([close])))

    assert PlanChangeReason.ASSESSMENT_DATE_CHANGED in {c.reason for c in changes}


def test_changed_availability_is_recorded_as_the_reason() -> None:
    courses = [course("Databases", exam_in_days=10)]

    changes = diff_plans(
        build_plan(snapshot(courses, minutes=120)),
        build_plan(snapshot(courses, minutes=45)),
    )

    assert PlanChangeReason.AVAILABILITY_CHANGED in {c.reason for c in changes}


def test_new_material_making_a_topic_teachable_is_reported() -> None:
    blocked = topic("Multiplication", coverage="missing")
    taught = TopicSnapshot(
        uuid=blocked.uuid, title="Multiplication", coverage_status="adequate"
    )
    before = course("Maths", [blocked], exam_in_days=15)
    after = CourseSnapshot(
        uuid=before.uuid,
        title="Maths",
        map_confirmed=True,
        topics=[taught],
        assessments=before.assessments,
    )

    changes = diff_plans(build_plan(snapshot([before])), build_plan(snapshot([after])))

    assert PlanChangeReason.NEW_MATERIAL_ADDED in {c.reason for c in changes}


# --- TEST 21 and 24: stability and idempotency -------------------------------------


def test_a_mission_already_under_way_is_not_replaced() -> None:
    """Someone twenty minutes in should not find the work swapped out."""
    snap = snapshot(
        [course(f"Course {i}", exam_in_days=8) for i in range(3)],
        active_mission_uuid=uuid4(),
    )

    plan = build_plan(snap)

    assert plan.today_mission is None
    assert any("active_mission_preserved" in w for w in plan.warnings)
    assert plan.roadmaps


def test_the_same_inputs_produce_the_same_snapshot_hash() -> None:
    """What makes a repeated planning job a no-op rather than a second plan."""
    snap = snapshot([course(f"Course {i}", exam_in_days=9) for i in range(4)])
    policy = get_policy()

    assert snapshot_hash(snap, policy) == snapshot_hash(snap, policy)


def test_changing_an_input_changes_the_snapshot_hash() -> None:
    policy = get_policy()
    courses = [course("Databases", exam_in_days=10)]

    assert snapshot_hash(snapshot(courses, minutes=120), policy) != snapshot_hash(
        snapshot(courses, minutes=45), policy
    )


def test_a_plan_records_the_policy_that_produced_it() -> None:
    """A plan generated last month stays explainable after weights change."""
    plan = build_plan(snapshot([course("Databases", exam_in_days=10)]))

    assert plan.policy_version == get_policy().version
    assert plan.planner_version
    assert plan.input_snapshot_hash


# --- explanations ------------------------------------------------------------------


def test_an_explanation_never_predicts_the_exam() -> None:
    """The one thing students most want to hear, and nothing here knows it."""
    snap = snapshot(
        [
            course(
                "Databases", [topic("SQL Joins", coverage="limited")], exam_in_days=3
            ),
            course(
                "Maths", [topic("Multiplication", coverage="missing")], exam_in_days=5
            ),
        ]
    )

    plan = build_plan(snap)

    for activity in plan.today_mission.activities:
        text = activity.reason_summary.lower()
        assert text
        for claim in ("will appear", "will be on", "guaranteed", "definitely"):
            assert claim not in text


def test_an_explanation_never_leaks_internal_scores() -> None:
    snap = snapshot([course("Databases", [topic("SQL Joins")], exam_in_days=6)])

    summary = build_plan(snap).today_mission.activities[0].reason_summary

    for leak in ("priority", "score", "weight", "deadline_risk"):
        assert leak not in summary.lower()


def test_a_deadline_is_stated_as_a_count_not_a_prediction() -> None:
    snap = snapshot([course("Databases", [topic("SQL Joins")], exam_in_days=12)])

    summary = build_plan(snap).today_mission.activities[0].reason_summary

    assert "12 days" in summary


def test_an_activity_with_no_reasons_explains_nothing_rather_than_inventing() -> None:
    from app.planning.schemas import ActivityType, PlannedActivity

    bare = PlannedActivity(
        course_uuid=uuid4(),
        activity_type=ActivityType.REVIEW_TOPIC,
        estimated_minutes=10,
    )

    assert explain_activity(bare) == ""


# --- the service surface -----------------------------------------------------------


def payload(snap) -> dict:
    return {"snapshot": snap.model_dump(mode="json")}


def test_planning_requires_the_internal_key(client: TestClient) -> None:
    response = client.post(
        "/api/v1/planning/plan", json=payload(snapshot([course("Databases")]))
    )

    assert response.status_code == 401


def test_a_plan_survives_the_json_round_trip(client: TestClient) -> None:
    snap = snapshot([course(f"Course {i}", exam_in_days=8 + i) for i in range(3)])

    response = client.post("/api/v1/planning/plan", json=payload(snap), headers=AUTH)

    assert response.status_code == 200
    plan = response.json()["plan"]
    mission = plan["today_mission"]
    assert (
        mission["planned_minutes"] + mission["buffer_minutes"]
        <= mission["available_minutes"]
    )
    assert plan["roadmaps"]
    assert all(a["reason_codes"] for a in mission["activities"])


def test_the_mission_endpoint_returns_only_today(client: TestClient) -> None:
    snap = snapshot([course("Databases", exam_in_days=9)])

    response = client.post("/api/v1/planning/mission", json=payload(snap), headers=AUTH)

    assert response.status_code == 200
    assert response.json()["mission"]["on_date"] == MONDAY.isoformat()


def test_a_student_with_no_availability_gets_a_requirement_not_an_error(
    client: TestClient,
) -> None:
    snap = PlanningSnapshot(
        student_uuid=STUDENT,
        timezone="Africa/Accra",
        for_date=MONDAY,
        courses=[course("Databases", exam_in_days=5)],
    )

    response = client.post("/api/v1/planning/plan", json=payload(snap), headers=AUTH)

    assert response.status_code == 200
    assert "availability_required" in response.json()["plan"]["warnings"]


def test_the_explain_endpoint_returns_factors_not_reasoning(
    client: TestClient,
) -> None:
    snap = snapshot([course("Databases", [topic("SQL Joins")], exam_in_days=6)])
    activity = build_plan(snap).today_mission.activities[0]

    response = client.post(
        "/api/v1/planning/explain",
        json={"activity": activity.model_dump(mode="json")},
        headers=AUTH,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reason_codes"]
    assert body["summary"]


def test_the_policy_endpoint_reports_the_version_in_force(
    client: TestClient,
) -> None:
    response = client.get("/api/v1/planning/policy", headers=AUTH)

    assert response.status_code == 200
    assert response.json()["policy_version"] == get_policy().version


def test_the_recovery_endpoint_keeps_completed_work(client: TestClient) -> None:
    snap = snapshot([course(f"Course {i}", exam_in_days=7) for i in range(3)])
    mission = mission_for(snap)
    done = mission.activities[0]

    response = client.post(
        "/api/v1/planning/recover",
        json={
            "snapshot": snap.model_dump(mode="json"),
            "mission": mission.model_dump(mode="json"),
            "completed_activity_uuids": [str(done.uuid)],
            "next_date": WEDNESDAY.isoformat(),
        },
        headers=AUTH,
    )

    assert response.status_code == 200
    body = response.json()
    returned = [a["uuid"] for a in body["carried_forward"] + body["deferred"]]
    assert str(done.uuid) not in returned


# --- the background job -------------------------------------------------------------


def test_the_planning_job_reports_what_it_produced() -> None:
    from app.jobs.handlers import handle_study_plan_generation

    snap = snapshot([course(f"Course {i}", exam_in_days=8 + i) for i in range(3)])
    job = planning_job({"snapshot": snap.model_dump(mode="json")})

    result = handle_study_plan_generation(job)

    assert result.data["mission_planned_minutes"] <= 120
    assert result.data["input_snapshot_hash"]
    assert result.data["policy_version"] == get_policy().version


def test_the_planning_job_rejects_a_payload_with_no_snapshot() -> None:
    from app.jobs.handlers import handle_study_plan_generation
    from app.jobs.worker import JobFailure

    job = planning_job({})

    with pytest.raises(JobFailure) as raised:
        handle_study_plan_generation(job)

    assert raised.value.code == "invalid_payload"
    assert not raised.value.retryable


def test_the_planning_job_is_partial_when_the_week_cannot_hold_the_work() -> None:
    """Partial is honest: the plan is real, and it does not cover everything."""
    from app.jobs.handlers import handle_study_plan_generation

    heavy = [
        course(
            f"Course {i}",
            [topic(f"T{j}", sequence=j) for j in range(8)],
            exam_in_days=5,
        )
        for i in range(5)
    ]
    job = planning_job(
        {"snapshot": snapshot(heavy, minutes=45).model_dump(mode="json")}
    )

    assert handle_study_plan_generation(job).partial
