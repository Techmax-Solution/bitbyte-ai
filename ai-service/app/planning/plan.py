"""Building a student's plan."""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime

import structlog

from app.planning.activities import generate_candidates
from app.planning.capacity import build_capacity_report, local_today
from app.planning.explain import describe_activities, explain_mission
from app.planning.mission import compose
from app.planning.policy import PlanningPolicy, get_policy
from app.planning.roadmap import build_roadmaps
from app.planning.schemas import (
    PLANNER_VERSION,
    CapacityStatus,
    CourseAllocation,
    PlanningSnapshot,
    StudentPlan,
)

logger = structlog.get_logger(__name__)

# How far ahead the capacity report looks when judging whether the work fits.
PLANNING_HORIZON_DAYS = 7


def snapshot_hash(snapshot: PlanningSnapshot, policy: PlanningPolicy) -> str:
    """A fingerprint of the inputs a plan was built from."""
    digest = hashlib.sha256()
    digest.update(f"{snapshot.student_uuid}|{snapshot.semester_uuid}\n".encode())
    # Hashed by content: Laravel need not bump a version when a student edits
    # their schedule, and a stale plan would look unchanged while being wrong.
    availability = snapshot.availability
    digest.update(f"availability:{availability.version}\n".encode())
    for day in sorted(availability.weekly, key=lambda d: d.weekday):
        digest.update(f"day:{day.weekday}:{day.minutes}\n".encode())
    for exception in sorted(availability.exceptions, key=lambda e: e.on_date):
        digest.update(f"exc:{exception.on_date}:{exception.minutes}\n".encode())
    for blocked in sorted(availability.blocked_dates):
        digest.update(f"blocked:{blocked}\n".encode())
    digest.update(f"policy:{policy.version}|planner:{PLANNER_VERSION}\n".encode())

    for course in sorted(snapshot.courses, key=lambda c: str(c.uuid)):
        digest.update(
            f"course:{course.uuid}|{course.state.value}|"
            f"{course.course_map_version}|{course.map_confirmed}\n".encode()
        )
        for assessment in sorted(course.assessments, key=lambda a: str(a.uuid)):
            digest.update(f"assess:{assessment.uuid}|{assessment.on_date}\n".encode())
        for topic in sorted(course.topics, key=lambda t: str(t.uuid)):
            digest.update(
                f"topic:{topic.uuid}|{topic.coverage_status}|"
                f"{topic.mastery_state.value}|{topic.is_completed}|"
                f"{topic.retrieval_due}\n".encode()
            )

    return digest.hexdigest()


def _past_assessment_warnings(snapshot: PlanningSnapshot, today: date) -> list[str]:
    """Assessment dates that have already gone."""
    warnings: list[str] = []
    for course in snapshot.active_courses:
        for assessment in course.assessments:
            if assessment.on_date is not None and assessment.on_date < today:
                warnings.append(
                    f"assessment_date_in_past:{assessment.uuid}:{course.uuid}"
                )
    return warnings


def _allocations(
    snapshot: PlanningSnapshot, mission, candidates
) -> list[CourseAllocation]:
    """How the session divided between courses, and what waited."""
    titles = {course.uuid: course.title for course in snapshot.courses}
    allocated: dict = {}
    priorities: dict = {}
    reasons: dict = {}

    for activity in mission.activities if mission else []:
        allocated[activity.course_uuid] = (
            allocated.get(activity.course_uuid, 0) + activity.estimated_minutes
        )
        priorities[activity.course_uuid] = max(
            priorities.get(activity.course_uuid, 0.0), activity.priority
        )
        for code in activity.reason_codes:
            reasons.setdefault(activity.course_uuid, [])
            if code not in reasons[activity.course_uuid]:
                reasons[activity.course_uuid].append(code)

    chosen = {a.uuid for a in (mission.activities if mission else [])}
    deferred: dict = {}
    for activity in candidates:
        if activity.uuid in chosen:
            continue
        deferred[activity.course_uuid] = (
            deferred.get(activity.course_uuid, 0) + activity.estimated_minutes
        )

    course_uuids = list(allocated) + [u for u in deferred if u not in allocated]
    return [
        CourseAllocation(
            course_uuid=course_uuid,
            course_title=titles.get(course_uuid, ""),
            allocated_minutes=allocated.get(course_uuid, 0),
            priority=round(priorities.get(course_uuid, 0.0), 2),
            reason_codes=reasons.get(course_uuid, []),
            deferred_minutes=deferred.get(course_uuid, 0),
        )
        for course_uuid in course_uuids
    ]


def build_plan(
    snapshot: PlanningSnapshot,
    policy: PlanningPolicy | None = None,
    now: datetime | None = None,
) -> StudentPlan:
    """Produce the complete plan for one student."""
    active = policy or get_policy()
    today = snapshot.for_date or local_today(snapshot.timezone, now)

    roadmaps = build_roadmaps(snapshot, today, active)
    candidates = generate_candidates(snapshot, today, active)
    mission = compose(snapshot, candidates, today, active)

    # Someone mid-session should not find the work swapped out; the change
    # belongs to the next mission.
    if snapshot.active_mission_uuid is not None:
        mission = None

    if mission is not None:
        describe_activities(mission.activities)
        describe_activities(mission.optional_activities)
        if mission.activities:
            mission.reason_summary = explain_mission(
                mission.activities, mission.planned_minutes
            )

    # Compared against real capacity, so a shortfall is stated not absorbed.
    required = sum(
        item.estimated_minutes
        for roadmap in roadmaps
        for item in roadmap.items
        if item.priority > 0 and not item.is_blocked
    )
    capacity = build_capacity_report(
        snapshot.availability, today, required_minutes=required, policy=active
    )

    warnings = _past_assessment_warnings(snapshot, today)
    if snapshot.active_mission_uuid is not None:
        warnings.append(f"active_mission_preserved:{snapshot.active_mission_uuid}")
    if capacity.status is CapacityStatus.NO_AVAILABILITY:
        warnings.append("availability_required")
    if capacity.has_shortfall:
        warnings.append(
            f"capacity_shortfall:{capacity.shortfall_minutes}_minutes_deferred"
        )
    for roadmap in roadmaps:
        warnings.extend(roadmap.warnings)

    plan = StudentPlan(
        student_uuid=snapshot.student_uuid,
        semester_uuid=snapshot.semester_uuid,
        capacity=capacity,
        roadmaps=roadmaps,
        course_allocations=_allocations(snapshot, mission, candidates),
        today_mission=mission,
        warnings=warnings,
        input_snapshot_hash=snapshot_hash(snapshot, active),
        planner_version=PLANNER_VERSION,
        policy_version=active.version,
        generated_at=now or datetime.now(UTC),
    )

    logger.info(
        "planning.plan_built",
        student_uuid=str(snapshot.student_uuid),
        courses=len(snapshot.active_courses),
        roadmaps=len(roadmaps),
        weekly_available=capacity.weekly_available_minutes,
        weekly_required=required,
        shortfall=capacity.shortfall_minutes,
        capacity_status=capacity.status.value,
        mission_minutes=mission.planned_minutes if mission else 0,
        mission_activities=len(mission.activities) if mission else 0,
        mission_locked=snapshot.active_mission_uuid is not None,
        snapshot_hash=plan.input_snapshot_hash[:12],
    )
    return plan
