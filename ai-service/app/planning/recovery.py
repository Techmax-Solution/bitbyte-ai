"""When the plan and the week disagree.

Missed sessions, half-finished missions, skipped activities, work moved to
another day. All of it comes down to one rule: **the plan bends, the student's
time does not.**

The failure this module exists to prevent is the guilt backlog. A missed Monday
becomes a 240-minute Wednesday, which is missed too, and Friday is 360 minutes,
and by the second week the plan is an accusation rather than a tool. The
student stops opening it, which is the only rational response to a list that
grows faster than anyone could work through it.

So nothing accumulates. A missed session is not a debt; it is information that
the work did not happen, and the response is to re-rank what remains against
the time that is actually left. High-priority work is protected, lower-priority
work moves or drops, and the student is told which — in plain terms, without
being characterised.

A skip is handled the same way and read narrowly. "I already know this" and "I
ran out of time" call for different scheduling, and neither is evidence about
the student's character or ability.
"""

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
    """What is left of a mission the student got part way through.

    Completed work stays completed. Regenerating the whole mission as
    unfinished because one activity was left would discard a real record of
    effort, and it is the quickest way to teach someone that finishing things
    here does not count.
    """
    return [
        activity
        for activity in mission.activities
        if activity.uuid not in completed_activity_uuids
    ]


def apply_skip(
    activity: PlannedActivity,
    reason: SkipReason | None,
) -> str:
    """What a skip means for scheduling, and only for scheduling.

    Returns the disposition: `defer`, `drop`, `needs_material` or `keep`.
    Deliberately narrow. A skip says something happened to one activity on one
    evening, and reading it as evidence about the student would be both
    unfounded and, applied over a term, quietly corrosive.
    """
    if reason is SkipReason.ALREADY_KNOW_THIS:
        # Taken at face value. The student is the authority on this, and
        # re-offering it tomorrow says otherwise.
        return "drop"
    if reason is SkipReason.NOT_RELEVANT:
        return "drop"
    if reason is SkipReason.NEED_MATERIAL:
        return "needs_material"
    if reason in {SkipReason.NOT_ENOUGH_TIME, SkipReason.PREFER_LATER}:
        return "defer"
    # No reason given, or "other". The work is still worth doing, but repeating
    # it immediately ignores whatever made them pass over it.
    return "defer"


def recover(
    snapshot: PlanningSnapshot,
    unfinished: list[PlannedActivity],
    next_date: date,
    policy: PlanningPolicy | None = None,
) -> RecoveryOutcome:
    """Decide what carries forward from work that did not happen.

    Only what fits the next session carries. The rest is reported as deferred
    rather than stacked, because a plan that grows every time life intervenes
    stops being a plan.
    """
    active = policy or get_policy()
    outcome = RecoveryOutcome()

    if not unfinished:
        outcome.summary = "Nothing is outstanding."
        return outcome

    available = remaining_capacity_on(snapshot.availability, next_date, 0, active)
    ranked = sorted(unfinished, key=lambda a: a.priority, reverse=True)

    # Skips the student has already explained are honoured before anything is
    # carried forward, so work they have dismissed does not keep returning.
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
    """A neutral sentence about what moved.

    Nothing here characterises the student. "You missed Monday" is a fact about
    a calendar; "you are falling behind" is a judgement, and a planner is in no
    position to make one — a missed session is as likely to mean illness or a
    shift at work as anything else.
    """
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
    """Whether work can move to a chosen day, and why not if it cannot.

    Guards the one move that quietly recreates the backlog: piling deferred
    work onto a day that is already full. The student is told the day is full
    rather than discovering it when the plan is undoable.
    """
    active = policy or get_policy()
    from app.planning.capacity import usable_on

    day_total, _ = usable_on(snapshot.availability, target_date, active)
    if day_total <= 0:
        return False, "no_study_time_on_that_day"

    # A day the student never set aside and a day already spoken for need
    # different answers: the first is a schedule they have to change, the
    # second is a choice about what to drop.
    room = remaining_capacity_on(
        snapshot.availability, target_date, already_planned_minutes, active
    )
    if activity.estimated_minutes > room:
        return False, "not_enough_time_left_that_day"
    return True, ""
