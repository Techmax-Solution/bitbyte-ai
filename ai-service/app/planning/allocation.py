"""Fitting the work into the time."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

import structlog

from app.planning.policy import PlanningPolicy, get_policy
from app.planning.schemas import PlannedActivity

logger = structlog.get_logger(__name__)


@dataclass
class Allocation:
    """The outcome of fitting candidates into one session."""

    selected: list[PlannedActivity] = field(default_factory=list)
    deferred: list[PlannedActivity] = field(default_factory=list)
    planned_minutes: int = 0
    unused_minutes: int = 0

    @property
    def course_uuids(self) -> list[UUID]:
        seen: list[UUID] = []
        for activity in self.selected:
            if activity.course_uuid not in seen:
                seen.append(activity.course_uuid)
        return seen


def _switch_cost(
    activity: PlannedActivity,
    course_minutes: dict[UUID, int],
    policy: PlanningPolicy,
) -> float:
    """What it costs to bring another course into this session."""
    if activity.course_uuid in course_minutes:
        return 0.0
    return policy.mission.context_switch_penalty_minutes * len(course_minutes)


def allocate(
    candidates: list[PlannedActivity],
    usable_minutes: int,
    policy: PlanningPolicy | None = None,
) -> Allocation:
    """Choose the most valuable set of activities that fits the time."""
    active = policy or get_policy()
    mission = active.mission
    allocation = Allocation()

    if usable_minutes <= 0 or not candidates:
        allocation.unused_minutes = max(0, usable_minutes)
        allocation.deferred = list(candidates)
        return allocation

    remaining = usable_minutes
    course_minutes: dict[UUID, int] = {}
    course_cap = max(
        active.duration.minimum_minutes,
        int(usable_minutes * mission.maximum_course_share),
    )

    # Highest value per minute, charged the cost of opening a new course.
    pool = sorted(candidates, key=lambda a: a.priority, reverse=True)
    considered: list[PlannedActivity] = []

    for activity in pool:
        if len(allocation.selected) >= mission.maximum_activities:
            considered.append(activity)
            continue

        minutes = activity.estimated_minutes
        if minutes > remaining:
            # Cutting a lesson to fit the clock changes what it teaches.
            considered.append(activity)
            continue

        already = course_minutes.get(activity.course_uuid, 0)
        if already + minutes > course_cap:
            considered.append(activity)
            continue

        is_new_course = activity.course_uuid not in course_minutes
        if is_new_course and len(course_minutes) >= mission.maximum_courses:
            considered.append(activity)
            continue

        # Opening another course has to be worth more than it costs.
        if is_new_course and course_minutes:
            cost = _switch_cost(activity, course_minutes, active)
            if activity.priority < cost:
                considered.append(activity)
                continue

        allocation.selected.append(activity)
        allocation.planned_minutes += minutes
        course_minutes[activity.course_uuid] = already + minutes
        remaining -= minutes

    allocation.deferred = considered
    allocation.unused_minutes = remaining

    logger.info(
        "planning.allocated",
        usable_minutes=usable_minutes,
        planned_minutes=allocation.planned_minutes,
        selected=len(allocation.selected),
        deferred=len(allocation.deferred),
        courses=len(course_minutes),
    )
    return allocation


def order_activities(
    activities: list[PlannedActivity],
    policy: PlanningPolicy | None = None,
) -> list[PlannedActivity]:
    """Sequence a session so it can actually be worked through."""
    from app.planning.schemas import ActivityType

    effort = {
        ActivityType.PREREQUISITE_REVIEW: 0,
        ActivityType.LEARN_NEW_TOPIC: 1,
        ActivityType.TOPIC_PRACTICE: 2,
        ActivityType.KNOWLEDGE_CHECK: 3,
        ActivityType.REVIEW_TOPIC: 4,
        ActivityType.CUMULATIVE_REVIEW: 4,
        ActivityType.REVISION_ACTIVITY: 4,
        ActivityType.FLASHCARD_REVIEW: 5,
        # Not study, so it sits at the end and never displaces learning.
        ActivityType.COVERAGE_RECOVERY: 9,
    }

    # So the most pressing subject opens the session.
    course_rank: dict[UUID, float] = {}
    for activity in activities:
        course_rank[activity.course_uuid] = max(
            course_rank.get(activity.course_uuid, 0.0), activity.priority
        )

    ordered = sorted(
        activities,
        key=lambda a: (
            # A chore, which must never sit ahead of learning however urgent the topic.
            1 if a.is_coverage_recovery else 0,
            # Foundations before anything that builds on them, across courses.
            0 if a.activity_type is ActivityType.PREREQUISITE_REVIEW else 1,
            # Then the most pressing course, keeping its activities adjacent.
            -course_rank.get(a.course_uuid, 0.0),
            # Then hardest first inside that course.
            effort.get(a.activity_type, 5),
            -a.priority,
        ),
    )

    for index, activity in enumerate(ordered):
        activity.sequence = index
    return ordered


def pick_optional(
    deferred: list[PlannedActivity],
    unused_minutes: int,
    policy: PlanningPolicy | None = None,
) -> list[PlannedActivity]:
    """Extra work offered but never required."""
    active = policy or get_policy()
    if unused_minutes < active.duration.minimum_minutes:
        return []

    chosen: list[PlannedActivity] = []
    for activity in deferred[:3]:
        if activity.estimated_minutes <= unused_minutes + 15:
            copy = activity.model_copy(update={"is_optional": True})
            chosen.append(copy)
        if len(chosen) >= 2:
            break
    return chosen
