"""Study capacity.

How much time a student actually has, computed deterministically.

Nothing in this module is a judgement call, and that is the point. Whether an
exam is four days away, whether tonight is a study night, whether 35 + 30 + 25
fits in 90 minutes — these are arithmetic, and arithmetic is exactly what a
language model is worst at and least auditable about. A planner that asks a
model to count days will eventually be confidently wrong about a deadline, and
the student finds out at the exam.

Two things here are easy to get quietly wrong.

**Local dates.** "Today" is the student's calendar day, not the server's. A
mission generated at 23:50 in Accra and one generated at 00:10 in the same
place must not be the same day's mission, and a server in another zone must not
decide that for them. Every date here is resolved through the student's
timezone.

**Availability that was never stated.** An empty schedule is an unanswered
question, not zero minutes and certainly not a default afternoon. The planner
reports `availability_required` and stops, because inventing capacity here
means inventing homework the student never agreed to.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import structlog

from app.planning.policy import PlanningPolicy, get_policy
from app.planning.schemas import (
    CapacityReport,
    CapacityStatus,
    StudentAvailability,
)

logger = structlog.get_logger(__name__)

DAYS_IN_WEEK = 7


def resolve_timezone(name: str) -> ZoneInfo:
    """The student's timezone, falling back to UTC on an unknown name.

    A bad timezone string must not fail planning outright. Falling back shifts
    a date boundary by hours; raising removes the student's plan entirely, and
    of the two, the first is far easier to notice and correct.
    """
    try:
        return ZoneInfo(name or "UTC")
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("planning.unknown_timezone", timezone=name)
        return ZoneInfo("UTC")


def local_today(timezone: str, now: datetime | None = None) -> date:
    """The student's current calendar day."""
    zone = resolve_timezone(timezone)
    moment = now.astimezone(zone) if now else datetime.now(zone)
    return moment.date()


def days_until(target: date | None, from_date: date) -> int | None:
    """Whole days from one local date to another.

    Calendar days rather than elapsed hours: an exam tomorrow morning is one
    day away whether it is now breakfast or midnight. Negative means the date
    has passed, which the caller must handle rather than clamp — a deadline in
    the past is a data problem to report, not a deadline of zero days.
    """
    if target is None:
        return None
    return (target - from_date).days


def minutes_on(availability: StudentAvailability, on_date: date) -> int:
    """Stated study minutes for one specific day.

    Precedence is deliberate and runs from most specific to least: a blocked
    date wins over an exception, which wins over the weekly pattern. The
    student saying "not this Friday" has to survive the fact that Friday is
    normally a study day.
    """
    if on_date in availability.blocked_dates:
        return 0

    for exception in availability.exceptions:
        if exception.on_date == on_date:
            return exception.minutes

    for day in availability.weekly:
        if day.weekday == on_date.weekday():
            return day.minutes

    return 0


def usable_on(
    availability: StudentAvailability,
    on_date: date,
    policy: PlanningPolicy | None = None,
) -> tuple[int, int]:
    """Study minutes for one day, split into usable time and buffer.

    Returns `(usable, buffer)`. Buffer is real time set aside rather than
    slack: estimates run over, sessions start late, and a plan that fills every
    stated minute fails on its first hard example.
    """
    active = policy or get_policy()
    return active.capacity.usable_minutes(minutes_on(availability, on_date))


def study_dates_in_window(
    availability: StudentAvailability,
    start: date,
    days: int,
) -> list[date]:
    """Every day in a window with time on it, in order."""
    return [
        start + timedelta(days=offset)
        for offset in range(days)
        if minutes_on(availability, start + timedelta(days=offset)) > 0
    ]


def weekly_capacity(
    availability: StudentAvailability,
    start: date,
    policy: PlanningPolicy | None = None,
) -> tuple[int, int, int]:
    """Stated, usable and day count for the seven days from `start`.

    Computed over a concrete window rather than the abstract weekly pattern so
    that exceptions and blocked dates are included. "Mon/Wed/Fri, 120 minutes"
    is 360 minutes in a normal week and 240 in a week the student blocked out,
    and planning against the first figure in the second week is how an
    impossible plan gets made.
    """
    active = policy or get_policy()
    stated = 0
    usable = 0
    day_count = 0

    for offset in range(DAYS_IN_WEEK):
        on_date = start + timedelta(days=offset)
        minutes = minutes_on(availability, on_date)
        if minutes <= 0:
            continue

        day_usable, _ = active.capacity.usable_minutes(minutes)
        stated += minutes
        usable += day_usable
        day_count += 1

    return stated, usable, day_count


def build_capacity_report(
    availability: StudentAvailability,
    start: date,
    required_minutes: int = 0,
    policy: PlanningPolicy | None = None,
) -> CapacityReport:
    """What the coming week holds, measured against what it needs.

    The shortfall is stated rather than absorbed. A planner that silently drops
    the work that does not fit and reports a complete week is lying by
    omission; one that carries it forward as debt builds the guilt backlog the
    specification forbids. Saying "there is 180 minutes of time and 300 minutes
    of high-priority work" is the only honest option, and it is also the only
    one the student can act on.
    """
    active = policy or get_policy()

    if not availability.is_configured:
        return CapacityReport(
            status=CapacityStatus.NO_AVAILABILITY,
            required_high_priority_minutes=required_minutes,
        )

    stated, usable, day_count = weekly_capacity(availability, start, active)
    shortfall = max(0, required_minutes - usable)

    if shortfall > 0:
        status = CapacityStatus.SHORTFALL
    elif usable and required_minutes >= usable * 0.85:
        status = CapacityStatus.TIGHT
    else:
        status = CapacityStatus.COMFORTABLE

    return CapacityReport(
        weekly_available_minutes=stated,
        weekly_usable_minutes=usable,
        required_high_priority_minutes=required_minutes,
        shortfall_minutes=shortfall,
        status=status,
        study_days_per_week=day_count,
    )


def next_study_date(
    availability: StudentAvailability,
    after: date,
    within_days: int = 14,
) -> date | None:
    """The next day with study time on it, if there is one soon.

    Used when work has to move. Rescheduling onto a day the student never said
    they were free is the same mistake as inventing availability, made one day
    at a time.
    """
    for offset in range(1, within_days + 1):
        candidate = after + timedelta(days=offset)
        if minutes_on(availability, candidate) > 0:
            return candidate
    return None


def remaining_capacity_on(
    availability: StudentAvailability,
    on_date: date,
    already_planned_minutes: int,
    policy: PlanningPolicy | None = None,
) -> int:
    """Room left on a day that already has work on it.

    Guards rescheduling. Moving an activity to a day that is already full is
    how deferred work quietly becomes an impossible day later in the week.
    """
    usable, _ = usable_on(availability, on_date, policy)
    return max(0, usable - already_planned_minutes)
