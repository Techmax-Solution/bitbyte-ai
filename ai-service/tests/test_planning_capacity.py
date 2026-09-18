"""Capacity and the one-budget rule.

The mandatory scenarios that the whole planning architecture exists to satisfy.
Seven courses do not get seven evenings; a missed Monday does not become a
double Wednesday; and no mission ever asks for more time than the student said
they had.
"""

from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import pytest

from app.planning.activities import generate_candidates
from app.planning.capacity import (
    build_capacity_report,
    days_until,
    local_today,
    minutes_on,
    next_study_date,
    weekly_capacity,
)
from app.planning.mission import compose
from app.planning.policy import get_policy
from app.planning.schemas import (
    Assessment,
    AvailabilityException,
    CapacityStatus,
    CourseSnapshot,
    CourseState,
    DayAvailability,
    MissedMission,
    PlanningSnapshot,
    StudentAvailability,
    StudentOverride,
    TopicSnapshot,
)

# A Monday, so weekday arithmetic in the tests is readable.
MONDAY = date(2026, 9, 21)
WEDNESDAY = MONDAY + timedelta(days=2)
STUDENT = uuid4()


def availability(minutes: int = 120, days=(0, 2, 4)) -> StudentAvailability:
    return StudentAvailability(
        weekly=[DayAvailability(weekday=d, minutes=minutes) for d in days]
    )


def topic(
    title: str,
    sequence: int = 0,
    coverage: str = "adequate",
    **kwargs,
) -> TopicSnapshot:
    return TopicSnapshot(
        uuid=uuid4(),
        title=title,
        sequence=sequence,
        coverage_status=coverage,
        **kwargs,
    )


def course(
    title: str,
    topics=None,
    exam_in_days: int | None = None,
    state: CourseState = CourseState.ACTIVE,
    **kwargs,
) -> CourseSnapshot:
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
        state=state,
        map_confirmed=True,
        topics=topics if topics is not None else [topic(f"{title} topic")],
        assessments=assessments,
        **kwargs,
    )


def snapshot(courses, avail=None, **kwargs) -> PlanningSnapshot:
    return PlanningSnapshot(
        student_uuid=STUDENT,
        timezone="Africa/Accra",
        for_date=MONDAY,
        availability=avail if avail is not None else availability(),
        courses=courses,
        **kwargs,
    )


def mission_for(snap: PlanningSnapshot, on_date: date = MONDAY):
    return compose(snap, generate_candidates(snap, on_date), on_date)


# --- TEST 1: seven courses, two hours ---------------------------------------------


def test_seven_courses_produce_one_mission_inside_one_budget() -> None:
    """The failure this architecture exists to prevent.

    Seven courses each planning a sensible two-hour evening is fourteen hours
    of work for someone who has two. Nobody writes that deliberately; it is
    what happens when courses plan independently and nothing adds the totals.
    """
    snap = snapshot([course(f"Course {i}", exam_in_days=10 + i) for i in range(7)])

    mission = mission_for(snap)

    assert mission.total_committed_minutes <= 120
    assert mission.available_minutes == 120


def test_a_course_is_not_entitled_to_a_daily_slot() -> None:
    """Seven courses, but only a handful can fit in two hours."""
    snap = snapshot([course(f"Course {i}", exam_in_days=20) for i in range(7)])

    mission = mission_for(snap)

    assert len(mission.course_uuids) < 7


# --- TEST 2: weekly capacity is a hard limit ---------------------------------------


def test_three_study_days_give_a_bounded_week() -> None:
    stated, usable, days = weekly_capacity(availability(), MONDAY)

    assert stated == 360
    assert usable <= 360
    assert days == 3


def test_work_beyond_the_week_is_reported_not_absorbed() -> None:
    """A planner that quietly drops the excess is lying by omission."""
    report = build_capacity_report(availability(), MONDAY, required_minutes=500)

    assert report.status is CapacityStatus.SHORTFALL
    assert report.has_shortfall
    assert report.shortfall_minutes == 500 - report.weekly_usable_minutes


# --- TEST 23: the invariant -------------------------------------------------------


@pytest.mark.parametrize("minutes", [15, 30, 45, 60, 90, 120, 180])
def test_a_mission_never_exceeds_the_time_available(minutes: int) -> None:
    """Asserted at every plausible session length, not just the convenient one."""
    snap = snapshot(
        [course(f"Course {i}", exam_in_days=5 + i) for i in range(5)],
        avail=availability(minutes=minutes),
    )

    mission = mission_for(snap)

    assert mission.total_committed_minutes <= minutes
    assert mission.fits_capacity


def test_planned_and_buffer_account_for_the_whole_session() -> None:
    snap = snapshot([course("Databases", exam_in_days=6)])

    mission = mission_for(snap)

    assert mission.planned_minutes + mission.buffer_minutes == mission.available_minutes


def test_optional_work_is_never_counted_as_required() -> None:
    snap = snapshot([course(f"Course {i}", exam_in_days=8) for i in range(6)])

    mission = mission_for(snap)

    assert mission.total_committed_minutes <= mission.available_minutes
    assert all(a.is_optional for a in mission.optional_activities)


# --- TEST 6: a missed session does not compound ------------------------------------


def test_a_missed_monday_does_not_make_a_double_wednesday() -> None:
    """No punitive backlog. Wednesday is still Wednesday."""
    missed_topics = [topic("SQL Joins"), topic("Normalization")]
    snap = snapshot(
        [course("Databases", topics=missed_topics, exam_in_days=9)],
        missed=[
            MissedMission(
                mission_uuid=uuid4(),
                on_date=MONDAY,
                planned_minutes=120,
                topic_uuids=[t.uuid for t in missed_topics],
            )
        ],
    )

    mission = mission_for(snap, WEDNESDAY)

    assert mission.total_committed_minutes <= 120


# --- TEST 8: reduced availability rebalances rather than accruing debt -------------


def test_reducing_availability_shrinks_the_mission() -> None:
    courses = [course(f"Course {i}", exam_in_days=7) for i in range(4)]

    before = mission_for(snapshot(courses, avail=availability(120)))
    after = mission_for(snapshot(courses, avail=availability(45)))

    assert before.total_committed_minutes <= 120
    assert after.total_committed_minutes <= 45


def test_a_short_session_is_not_destroyed_by_buffer() -> None:
    """Ten minutes off two hours is prudent; off twenty minutes it is half."""
    policy = get_policy()
    usable_long, buffer_long = policy.capacity.usable_minutes(120)
    usable_short, buffer_short = policy.capacity.usable_minutes(20)

    assert buffer_long > 0
    assert buffer_short == 0
    assert usable_short == 20
    assert usable_long + buffer_long == 120


# --- availability that was never stated -------------------------------------------


def test_missing_availability_is_a_question_not_zero() -> None:
    """Inventing capacity here means inventing homework nobody agreed to."""
    snap = snapshot([course("Databases", exam_in_days=3)], avail=StudentAvailability())

    mission = mission_for(snap)

    assert mission.capacity_status is CapacityStatus.NO_AVAILABILITY
    assert "availability_required" in mission.warnings
    assert mission.activities == []


def test_a_non_study_day_yields_an_empty_mission_not_an_error() -> None:
    tuesday = MONDAY + timedelta(days=1)

    mission = mission_for(snapshot([course("Databases", exam_in_days=4)]), tuesday)

    assert mission.available_minutes == 0
    assert mission.activities == []


# --- availability precedence -------------------------------------------------------


def test_a_blocked_date_overrides_a_normal_study_day() -> None:
    avail = availability()
    avail = StudentAvailability(weekly=avail.weekly, blocked_dates=[MONDAY])

    assert minutes_on(avail, MONDAY) == 0


def test_an_exception_overrides_the_weekly_pattern() -> None:
    avail = StudentAvailability(
        weekly=availability().weekly,
        exceptions=[AvailabilityException(on_date=MONDAY, minutes=30)],
    )

    assert minutes_on(avail, MONDAY) == 30


def test_a_student_saying_they_have_thirty_minutes_is_obeyed() -> None:
    snap = snapshot(
        [course(f"Course {i}", exam_in_days=4) for i in range(3)],
        override=StudentOverride(available_minutes=30),
    )

    mission = mission_for(snap)

    assert mission.available_minutes == 30
    assert mission.total_committed_minutes <= 30


def test_rescheduling_finds_a_day_the_student_actually_has() -> None:
    """Moving work onto a day nobody agreed to is inventing availability."""
    assert next_study_date(availability(), MONDAY) == WEDNESDAY


# --- TEST 25: local dates ----------------------------------------------------------


def test_today_means_the_students_local_day() -> None:
    """Late evening in Accra is already tomorrow in Tokyo."""
    late = datetime(2026, 9, 21, 23, 30, tzinfo=UTC)

    assert local_today("UTC", late) == date(2026, 9, 21)
    assert local_today("Asia/Tokyo", late) == date(2026, 9, 22)


def test_an_unknown_timezone_falls_back_rather_than_failing() -> None:
    """A bad string should shift a boundary, not delete someone's plan."""
    assert local_today("Not/AZone", datetime(2026, 9, 21, 12, tzinfo=UTC)) == (
        date(2026, 9, 21)
    )


def test_a_past_date_reports_as_negative_rather_than_clamping() -> None:
    """A deadline that has gone is a data problem, not a deadline of zero days."""
    assert days_until(MONDAY - timedelta(days=4), MONDAY) == -4


# --- TEST 19: archived courses -----------------------------------------------------


def test_an_archived_course_receives_no_activities() -> None:
    snap = snapshot(
        [
            course("Active", exam_in_days=10),
            course("Archived", exam_in_days=2, state=CourseState.ARCHIVED),
        ]
    )

    mission = mission_for(snap)
    archived = next(c for c in snap.courses if c.title == "Archived")

    assert archived.uuid not in mission.course_uuids


def test_a_paused_course_receives_no_activities() -> None:
    snap = snapshot(
        [
            course("Active", exam_in_days=10),
            course("Paused", exam_in_days=2, state=CourseState.PAUSED),
        ]
    )

    paused = next(c for c in snap.courses if c.title == "Paused")

    assert paused.uuid not in mission_for(snap).course_uuids


def test_a_course_the_student_excluded_today_is_left_out() -> None:
    courses = [course("Wanted", exam_in_days=10), course("Not today", exam_in_days=3)]
    excluded = courses[1]
    snap = snapshot(
        courses, override=StudentOverride(exclude_course_uuids=[excluded.uuid])
    )

    assert excluded.uuid not in mission_for(snap).course_uuids
