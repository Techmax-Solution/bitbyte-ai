"""When the plan and the week disagree."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from uuid import UUID

import structlog

from app.planning.capacity import next_study_date, remaining_capacity_on
from app.planning.policy import PlanningPolicy, get_policy
from app.planning.schemas import (
    Mission,
    PlannedActivity,
    PlanningSnapshot,
    SkipReason,
    StudentAvailability,
)

logger = structlog.get_logger(__name__)


@dataclass
class RecoveryOutcome:
    """What survives from a session that did not go to plan."""

    still_relevant: list[PlannedActivity] = field(default_factory=list)
    deferred: list[PlannedActivity] = field(default_factory=list)
    dropped: list[PlannedActivity] = field(default_factory=list)
    summary: str = ""

    @property
    def deferred_minutes(self) -> int:
        return sum(a.estimated_minutes for a in self.deferred)


def remaining_after_partial(
    mission: Mission,
    completed_activity_uuids: set[UUID],
) -> list[PlannedActivity]:
    """What is left of a mission the student got part way through."""
    return [
        activity
        for activity in mission.activities
        if activity.uuid not in completed_activity_uuids
    ]


def apply_skip(
    activity: PlannedActivity,
    reason: SkipReason | None,
) -> str:
    """What a skip means for scheduling, and only for scheduling."""
    if reason is SkipReason.ALREADY_KNOW_THIS:
        # The student is the authority; re-offering it tomorrow says otherwise.
        return "drop"
    if reason is SkipReason.NOT_RELEVANT:
        return "drop"
    if reason is SkipReason.NEED_MATERIAL:
        return "needs_material"
    if reason in {SkipReason.NOT_ENOUGH_TIME, SkipReason.PREFER_LATER}:
        return "defer"
    # Still worth doing, but repeating it immediately ignores why they passed.
    return "defer"


def recover(
    snapshot: PlanningSnapshot,
    unfinished: list[PlannedActivity],
    next_date: date,
    policy: PlanningPolicy | None = None,
) -> RecoveryOutcome:
    """Decide what carries forward from work that did not happen."""
    active = policy or get_policy()
    outcome = RecoveryOutcome()

    if not unfinished:
        outcome.summary = "Nothing is outstanding."
        return outcome

    available = remaining_capacity_on(snapshot.availability, next_date, 0, active)
    ranked = sorted(unfinished, key=lambda a: a.priority, reverse=True)

    # So work they have dismissed does not keep returning.
    dismissed = {
        skip.topic_uuid
        for skip in snapshot.skipped
        if apply_skip_reason_is_final(skip.reason)
    }

    remaining = available
    for activity in ranked:
        if activity.topic_uuid in dismissed:
            outcome.dropped.append(activity)
            continue
        if activity.estimated_minutes <= remaining:
            outcome.still_relevant.append(activity)
            remaining -= activity.estimated_minutes
        else:
            outcome.deferred.append(activity)

    outcome.summary = _summarise(outcome, snapshot.availability, next_date)

    logger.info(
        "planning.recovered",
        unfinished=len(unfinished),
        carried=len(outcome.still_relevant),
        deferred=len(outcome.deferred),
        dropped=len(outcome.dropped),
        next_date=str(next_date),
    )
    return outcome


def apply_skip_reason_is_final(reason: SkipReason | None) -> bool:
    """Whether a skip reason means the work should stop being offered."""
    return reason in {SkipReason.ALREADY_KNOW_THIS, SkipReason.NOT_RELEVANT}


def _summarise(
    outcome: RecoveryOutcome,
    availability: StudentAvailability,
    next_date: date,
) -> str:
    """A neutral sentence about what moved."""
    if not outcome.deferred and not outcome.dropped:
        return "Your plan is unchanged."

    parts = []
    if outcome.still_relevant:
        parts.append(f"{len(outcome.still_relevant)} activity(s) kept")
    if outcome.deferred:
        later = next_study_date(availability, next_date)
        when = f" to {later.isoformat()}" if later else ""
        parts.append(f"{len(outcome.deferred)} moved{when}")
    if outcome.dropped:
        parts.append(f"{len(outcome.dropped)} removed")

    return "Your plan has been rebalanced: " + ", ".join(parts) + "."


def can_reschedule_to(
    snapshot: PlanningSnapshot,
    activity: PlannedActivity,
    target_date: date,
    already_planned_minutes: int = 0,
    policy: PlanningPolicy | None = None,
) -> tuple[bool, str]:
    """Whether work can move to a chosen day, and why not if it cannot."""
    active = policy or get_policy()
    from app.planning.capacity import usable_on

    day_total, _ = usable_on(snapshot.availability, target_date, active)
    if day_total <= 0:
        return False, "no_study_time_on_that_day"

    # One is a schedule they must change, the other a choice about what to drop.
    room = remaining_capacity_on(
        snapshot.availability, target_date, already_planned_minutes, active
    )
    if activity.estimated_minutes > room:
        return False, "not_enough_time_left_that_day"
    return True, ""
