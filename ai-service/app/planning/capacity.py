"""Study capacity."""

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
    """The student's timezone, falling back to UTC on an unknown name."""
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
    """Whole days from one local date to another."""
    if target is None:
        return None
    return (target - from_date).days


def minutes_on(availability: StudentAvailability, on_date: date) -> int:
    """Stated study minutes for one specific day."""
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
    """Study minutes for one day, split into usable time and buffer."""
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
    """Stated, usable and day count for the seven days from `start`."""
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
    """What the coming week holds, measured against what it needs."""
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
    """The next day with study time on it, if there is one soon."""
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
    """Room left on a day that already has work on it."""
    usable, _ = usable_on(availability, on_date, policy)
    return max(0, usable - already_planned_minutes)
