"""How far away the exam is.

Arithmetic, and only arithmetic. No model is asked how many days remain,
because that is a calculation a model would occasionally get wrong in a way
nobody would notice until a student was told to start final preparation for the
wrong week.

Dates are compared in the student's own timezone. An exam on the 20th is two
days away on the 18th in Accra and may be one day away at the same instant in
Auckland, and a server-UTC comparison gets one of those wrong - which is the
same bug Phase 6 had to avoid for review scheduling.

Three states the rest of the phase has to handle rather than assume away:

- **No date.** Revision can still be entered by choice; there is simply no
  deadline to be urgent about.
- **Past date.** No future preparation is produced for an assessment that has
  happened. The history stays readable.
- **Date moved.** Recomputed from the date, never remembered from the last run,
  so an exam pushed back stops being an emergency immediately.
"""

from __future__ import annotations

from datetime import date, datetime
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import structlog

from app.revision.policy import RevisionPolicyConfig, get_policy, stage_for
from app.revision.schemas import ExamHorizon, RevisionStage

logger = structlog.get_logger(__name__)


def today_for(timezone: str | None, now: datetime | None = None) -> date:
    """The student's current date, not the server's.

    An unknown timezone falls back to UTC rather than raising: a wrong day is
    better than a failed request, and the fallback is logged so it can be
    fixed.
    """
    moment = now or datetime.now(tz=ZoneInfo("UTC"))
    if not timezone:
        return moment.date()
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("revision.unknown_timezone", timezone=timezone)
        return moment.date()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=ZoneInfo("UTC"))
    return moment.astimezone(zone).date()


def horizon_for(
    assessment_uuid: UUID | None = None,
    title: str = "",
    on_date: date | None = None,
    weight: float | None = None,
    timezone: str | None = None,
    now: datetime | None = None,
    student_initiated: bool = False,
    policy: RevisionPolicyConfig | None = None,
) -> ExamHorizon:
    """How far away an assessment is, and what stage that implies.

    `student_initiated` can raise the stage but never lower it. A student who
    asks to revise gets revision emphasis whatever the calendar says; one whose
    exam is in three days does not get to opt out of it being in three days.
    """
    active = policy or get_policy()
    as_of = today_for(timezone, now)

    if on_date is None:
        stage = RevisionStage.REVISION if student_initiated else RevisionStage.NORMAL
        return ExamHorizon(
            assessment_uuid=assessment_uuid,
            title=title,
            as_of=as_of,
            days_remaining=None,
            stage=stage,
            weight=weight,
        )

    days = (on_date - as_of).days
    stage = stage_for(days, active)

    # A student asking to revise is honoured, unless the assessment has already
    # happened - preparing for a past exam is the one thing choice cannot fix.
    if student_initiated and stage is RevisionStage.NORMAL:
        stage = RevisionStage.REVISION

    return ExamHorizon(
        assessment_uuid=assessment_uuid,
        title=title,
        on_date=on_date,
        as_of=as_of,
        days_remaining=days,
        stage=stage,
        weight=weight,
    )


def allows_new_learning(
    horizon: ExamHorizon, policy: RevisionPolicyConfig | None = None
) -> bool:
    """Whether first-time teaching is still a reasonable use of the time left.

    Revision mode does not mean never learn anything new. A confirmed topic
    that has never been taught and has usable material may still be worth a
    lesson at two weeks out; at two days it usually is not, and the honest
    answer is to protect what the student already has.
    """
    active = policy or get_policy()
    if horizon.days_remaining is None:
        return True
    return horizon.days_remaining > active.horizon.discourage_new_learning_days


def urgency(
    horizon: ExamHorizon, policy: RevisionPolicyConfig | None = None
) -> float:
    """How much the deadline should raise everything, from 1.0 upwards.

    A multiplier rather than an addition. Adding a constant for proximity would
    raise a well-evidenced topic as much as a weak one and flatten the ordering
    exactly when the ordering matters most.

    No date means no urgency: 1.0, and the ordering comes from the evidence
    alone.
    """
    active = policy or get_policy()
    days = horizon.days_remaining
    if days is None or days < 0:
        return 1.0

    window = active.horizon.revision_starts_days
    if days >= window:
        return 1.0

    ceiling = active.risk.proximity_multiplier_max
    closeness = (window - days) / window
    return round(1.0 + (ceiling - 1.0) * closeness, 4)


def is_actionable(horizon: ExamHorizon) -> bool:
    """Whether preparation should be produced for this assessment at all.

    False once the date has passed. Producing revision for an exam that has
    happened wastes the student's time and suggests the system is not paying
    attention.
    """
    return not horizon.is_past
