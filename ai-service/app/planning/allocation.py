"""Fitting the work into the time.

This is where the phase's central rule is enforced: **the student has one time
budget, not one per course.**

Seven courses each proposing a sensible two-hour evening produces fourteen
hours of work for someone who has two. That failure is not a bug anyone writes
deliberately; it is what happens when each course plans independently and
nobody adds the totals. So no course plans anything here. Every candidate from
every course competes for the same minutes, and the selection ends when the
minutes run out.

Three things shape the result beyond raw priority.

**A ceiling per course.** Without it, one urgent exam takes the whole evening
and genuinely due work elsewhere waits another day. With it, an urgent course
takes the largest share and the others still get seen.

**A cost for switching courses.** Four topics in four courses in ninety minutes
is technically a high-scoring plan and a bad evening — each switch spends time
and attention on re-orientation rather than learning. Switching is charged
against the value of adding another course, so the planner prefers depth unless
breadth is clearly worth more.

**A minimum worth doing.** An activity squeezed into the last four minutes is
an interruption, not a session. Leftover time goes to the buffer instead.

What comes out is a plan that fits. What does not fit is reported as deferred,
never carried as debt.
"""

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
    """What it costs to bring another course into this session.

    Charged only for a course not yet represented, so a second activity in a
    course already open is free. That is the asymmetry that produces "50 minutes
    on one thing, 35 on another" rather than six ten-minute fragments.
    """
    if activity.course_uuid in course_minutes:
        return 0.0
    return policy.mission.context_switch_penalty_minutes * len(course_minutes)


def allocate(
    candidates: list[PlannedActivity],
    usable_minutes: int,
    policy: PlanningPolicy | None = None,
) -> Allocation:
    """Choose the most valuable set of activities that fits the time.

    A greedy pass over value density rather than an exact optimisation. The
    difference between the two is a few minutes of theoretical utility; the
    difference in explainability is total, and a plan a student cannot follow
    the logic of is one they will not trust.
    """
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

    # Highest value per minute first, with the cost of opening a new course
    # charged against it.
    pool = sorted(candidates, key=lambda a: a.priority, reverse=True)
    considered: list[PlannedActivity] = []

    for activity in pool:
        if len(allocation.selected) >= mission.maximum_activities:
            considered.append(activity)
            continue

        minutes = activity.estimated_minutes
        if minutes > remaining:
            # Too big for what is left. A shorter variant is not invented here:
            # cutting a lesson to fit the clock changes what it teaches.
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
    """Sequence a session so it can actually be worked through.

    Two rules, both pedagogical rather than arithmetic. Prerequisite work comes
    first, because its whole purpose is to make what follows make sense.
    Activities from one course stay together, so the student changes subject as
    few times as the plan allows.

    Within those, harder work sits earlier, while attention is freshest.
    """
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
        # Not study, and quick. It sits at the end so it never displaces
        # learning from the start of a session.
        ActivityType.COVERAGE_RECOVERY: 9,
    }

    # Course order is set by the strongest activity in each, so the most
    # pressing subject opens the session.
    course_rank: dict[UUID, float] = {}
    for activity in activities:
        course_rank[activity.course_uuid] = max(
            course_rank.get(activity.course_uuid, 0.0), activity.priority
        )

    ordered = sorted(
        activities,
        key=lambda a: (
            # Not study. Asking someone to go and find a PDF is a chore, and it
            # must never sit ahead of learning in a session however urgent the
            # underlying topic is.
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
    """Extra work offered but never required.

    Optional activities exist so a student with more time than they said is not
    stuck, and they are kept strictly out of the committed total. Counting them
    would reintroduce exactly the over-scheduling the rest of this module
    prevents.
    """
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
