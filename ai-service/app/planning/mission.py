"""Today's Mission."""

from __future__ import annotations

from datetime import UTC, date, datetime

import structlog

from app.planning.allocation import allocate, order_activities, pick_optional
from app.planning.capacity import minutes_on, usable_on
from app.planning.policy import PlanningPolicy, get_policy
from app.planning.schemas import (
    PLANNER_VERSION,
    CapacityStatus,
    Mission,
    PlannedActivity,
    PlanningSnapshot,
)

logger = structlog.get_logger(__name__)


def _summarise(
    activities: list[PlannedActivity], capacity_status: CapacityStatus
) -> str:
    """One neutral sentence describing the session."""
    if capacity_status is CapacityStatus.NO_AVAILABILITY:
        return "Set your study availability to get a plan for today."
    if not activities:
        return "Nothing is due today."

    study = [a for a in activities if not a.is_coverage_recovery]
    recovery = [a for a in activities if a.is_coverage_recovery]
    courses = len({a.course_uuid for a in activities})
    minutes = sum(a.estimated_minutes for a in activities)

    if not study and recovery:
        return f"{len(recovery)} topic(s) need material before they can be studied."

    subject = "course" if courses == 1 else "courses"
    summary = f"{minutes} minutes across {courses} {subject}."
    if recovery:
        summary += f" {len(recovery)} topic(s) need material added."
    return summary


def compose(
    snapshot: PlanningSnapshot,
    candidates: list[PlannedActivity],
    for_date: date,
    policy: PlanningPolicy | None = None,
) -> Mission:
    """Build one feasible mission for one day."""
    active = policy or get_policy()

    if not snapshot.availability.is_configured and (
        snapshot.override is None or snapshot.override.available_minutes is None
    ):
        # An unanswered question, not zero minutes and not a default afternoon.
        # Inventing capacity here means inventing homework nobody agreed to.
        return Mission(
            student_uuid=snapshot.student_uuid,
            on_date=for_date,
            capacity_status=CapacityStatus.NO_AVAILABILITY,
            reason_summary=_summarise([], CapacityStatus.NO_AVAILABILITY),
            warnings=["availability_required"],
            planner_version=PLANNER_VERSION,
            policy_version=active.version,
            generated_at=datetime.now(UTC),
        )

    # Replaces today's pattern rather than editing it, so tomorrow is unaffected.
    if (
        snapshot.override is not None
        and snapshot.override.available_minutes is not None
    ):
        available = max(0, snapshot.override.available_minutes)
        usable, buffer = active.capacity.usable_minutes(available)
    else:
        available = minutes_on(snapshot.availability, for_date)
        usable, buffer = usable_on(snapshot.availability, for_date, active)

    if available <= 0:
        return Mission(
            student_uuid=snapshot.student_uuid,
            on_date=for_date,
            available_minutes=0,
            capacity_status=CapacityStatus.COMFORTABLE,
            reason_summary="No study time is scheduled for today.",
            planner_version=PLANNER_VERSION,
            policy_version=active.version,
            generated_at=datetime.now(UTC),
        )

    allocation = allocate(candidates, usable, active)
    ordered = order_activities(allocation.selected, active)
    optional = pick_optional(allocation.deferred, allocation.unused_minutes, active)

    # An activity that would fit was already offered the slot and declined it,
    # so the remainder is genuine slack.
    total_buffer = buffer + allocation.unused_minutes

    status = CapacityStatus.COMFORTABLE
    if allocation.deferred and allocation.planned_minutes >= usable * 0.9:
        status = CapacityStatus.TIGHT

    mission = Mission(
        student_uuid=snapshot.student_uuid,
        on_date=for_date,
        available_minutes=available,
        planned_minutes=allocation.planned_minutes,
        buffer_minutes=total_buffer,
        activities=ordered,
        optional_activities=optional,
        reason_summary=_summarise(ordered, status),
        capacity_status=status,
        planner_version=PLANNER_VERSION,
        policy_version=active.version,
        generated_at=datetime.now(UTC),
    )

    # Asserted, not trusted: a silent violation surfaces as a student handed
    # more work than they have time for.
    if not mission.fits_capacity:
        raise AssertionError(
            "mission exceeds capacity: "
            f"{mission.total_committed_minutes} > {mission.available_minutes}"
        )

    logger.info(
        "planning.mission_composed",
        student_uuid=str(snapshot.student_uuid),
        on_date=str(for_date),
        available_minutes=available,
        planned_minutes=mission.planned_minutes,
        buffer_minutes=mission.buffer_minutes,
        activities=len(mission.activities),
        courses=len(mission.course_uuids),
        optional=len(mission.optional_activities),
        capacity_status=status.value,
    )
    return mission
