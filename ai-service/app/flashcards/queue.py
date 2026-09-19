"""Building a review queue.

Which cards to show now, in what order, and how many of them fit.

The constraint that shapes everything is the time budget. Phase 4 allocated ten
minutes of flashcard review inside a student's evening; returning every due
card is not a fuller queue, it is a queue nobody finishes, and a plan whose
activities cannot be completed stops being believed after about a week. So the
queue is cut to what fits and the remainder is reported as deferred rather than
quietly omitted.

Ordering is the other half. Cards are not shown by date, because a card three
weeks overdue has decayed much further than one due this morning and putting
them in date order leaves the worst-forgotten cards last. The priority is
overdue-ness relative to the interval the card had earned, which is the honest
measure of how much has been lost.

Two limits protect the student rather than the plan:

- **New cards are rationed.** Generation produces a topic's cards in one batch;
  introducing all of them at once makes a first session of forty unfamiliar
  cards and a second session nobody opens.
- **No single topic may dominate.** A topic with a large backlog would
  otherwise crowd out every other course the student is due to review, which is
  precisely the cross-course starvation Phase 4 works to avoid.

Nothing here decides *whether* the student reviews today, or which course they
study. Phase 4 owns that; this fulfils a scheduled requirement.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import structlog

from app.flashcards.policy import FlashcardPolicy, get_policy
from app.flashcards.schemas import (
    CardStatus,
    DueStatus,
    Flashcard,
    FlashcardReviewState,
    QueuedCard,
    ReviewQueue,
    ReviewQueueRequest,
    SchedulerState,
)
from app.planning.capacity import resolve_timezone

logger = structlog.get_logger(__name__)


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def end_of_local_day(now: datetime, timezone: str) -> datetime:
    """The last instant of the student's current calendar day, in UTC.

    Due dates are absolute instants, but "due today" is a question about
    somebody's calendar. A card due at 23:30 in Accra is due today for a
    student in Accra and tomorrow for a server in UTC, and comparing against
    server time would hide it from them until the following evening.
    """
    zone = resolve_timezone(timezone)
    local = _as_utc(now).astimezone(zone)
    end = local.replace(hour=23, minute=59, second=59, microsecond=999999)
    return end.astimezone(UTC)


def due_status(
    card: Flashcard,
    state: FlashcardReviewState,
    now: datetime,
    timezone: str = "UTC",
) -> DueStatus:
    """Whether this card wants reviewing, from the student's point of view."""
    if state.suspended or card.status is not CardStatus.ACTIVE:
        return DueStatus.SUSPENDED
    if state.state is SchedulerState.NEW or state.due_at is None:
        return DueStatus.NEW

    due_at = _as_utc(state.due_at)
    moment = _as_utc(now)

    if state.state in {SchedulerState.LEARNING, SchedulerState.RELEARNING}:
        # Learning steps are measured in minutes, so they are compared against
        # the clock rather than against the end of the day: a card due in ten
        # minutes is not due now.
        return DueStatus.LEARNING if due_at > moment else DueStatus.DUE

    if due_at <= moment:
        overdue_days = (moment - due_at).total_seconds() / 86400
        interval = max(1.0, state.current_interval_days)
        return DueStatus.OVERDUE if overdue_days > interval * 0.5 else DueStatus.DUE

    # Not yet due by the clock, but due before this student's day ends.
    if due_at <= end_of_local_day(now, timezone):
        return DueStatus.DUE
    return DueStatus.NOT_DUE


def _overdue_days(state: FlashcardReviewState, now: datetime) -> float:
    if state.due_at is None:
        return 0.0
    delta = (_as_utc(now) - _as_utc(state.due_at)).total_seconds() / 86400
    return max(0.0, delta)


def _priority(
    card: Flashcard,
    state: FlashcardReviewState,
    status: DueStatus,
    now: datetime,
) -> tuple[float, list[str]]:
    """How badly this card needs reviewing, and why.

    Relative overdue-ness dominates: a card two days past a three-day interval
    has decayed further than one two days past a three-month interval, and
    absolute lateness would rank them the wrong way round.
    """
    reasons: list[str] = []
    overdue = _overdue_days(state, now)
    interval = max(1.0, state.current_interval_days)

    score = 0.0
    if status is DueStatus.LEARNING or state.state in {
        SchedulerState.LEARNING,
        SchedulerState.RELEARNING,
    }:
        # A card in a learning step is mid-acquisition. Finishing it is worth
        # more than starting something else.
        score += 100.0
        reasons.append("in_learning_step")

    if overdue > 0:
        score += 20.0 * min(4.0, overdue / interval)
        reasons.append("overdue" if status is DueStatus.OVERDUE else "due")
    elif status is DueStatus.DUE:
        score += 10.0
        reasons.append("due_today")

    if state.lapse_count:
        # A card forgotten before is a card worth catching early.
        score += min(10.0, 2.5 * state.lapse_count)
        reasons.append("previously_lapsed")

    if status is DueStatus.NEW:
        score += 1.0
        reasons.append("new_card")

    if not reasons:
        reasons.append("not_due")
    return score, reasons


def _interleave(cards: list[QueuedCard], policy: FlashcardPolicy) -> list[QueuedCard]:
    """Stop one topic from filling the session.

    Cards stay in priority order within a topic; what changes is that a topic
    which has already taken its share yields to the next one. The alternative -
    strict priority - gives a student with a big backlog in one topic a session
    that is entirely that topic, however many other courses are due.
    """
    if not cards:
        return cards

    limit = max(1, int(len(cards) * policy.queue.maximum_topic_share))
    by_topic: dict[str, list[QueuedCard]] = {}
    for queued in cards:
        key = str(queued.card.topic_uuid or queued.card.topic_title or "untopiced")
        by_topic.setdefault(key, []).append(queued)

    if len(by_topic) <= 1:
        return cards

    ordered: list[QueuedCard] = []
    taken: dict[str, int] = {}
    deferred: list[QueuedCard] = []

    for queued in cards:
        key = str(queued.card.topic_uuid or queued.card.topic_title or "untopiced")
        if taken.get(key, 0) >= limit:
            deferred.append(queued)
            continue
        taken[key] = taken.get(key, 0) + 1
        ordered.append(queued)

    ordered.extend(deferred)
    return ordered


def build_queue(
    request: ReviewQueueRequest, policy: FlashcardPolicy | None = None
) -> ReviewQueue:
    """The cards to review now, ordered and cut to fit.

    Cards and their schedule states arrive in the request. Laravel owns both,
    and a queue built from this service's own mirror of somebody's due dates
    would be a queue for a week that no longer exists.
    """
    active = policy or get_policy()
    limits = active.queue
    now = _as_utc(request.now or datetime.now(UTC))

    states = {state.card_uuid: state for state in request.states}
    courses = set(request.course_uuids)
    topics = set(request.topic_uuids)

    considered: list[QueuedCard] = []
    skipped_unreviewable = 0

    for card in request.cards:
        # A stale, invalid or archived card never enters a normal queue. It has
        # stopped being course-grounded, and reviewing it would have the
        # student practise something the materials no longer support.
        if card.status is not CardStatus.ACTIVE:
            skipped_unreviewable += 1
            continue
        if courses and card.course_uuid not in courses:
            continue
        if topics and card.topic_uuid not in topics:
            continue

        state = states.get(card.uuid) or FlashcardReviewState(
            card_uuid=card.uuid,
            student_uuid=request.student_uuid,
            topic_uuid=card.topic_uuid,
            course_uuid=card.course_uuid,
        )
        if state.suspended:
            skipped_unreviewable += 1
            continue

        status = due_status(card, state, now, request.timezone)
        if status is DueStatus.NOT_DUE or status is DueStatus.SUSPENDED:
            continue
        if status is DueStatus.LEARNING:
            # Scheduled for later in this sitting but not yet: not shown now.
            continue

        score, reasons = _priority(card, state, status, now)
        considered.append(
            QueuedCard(
                card=card,
                state=state,
                due_status=status,
                overdue_days=round(_overdue_days(state, now), 4),
                priority=round(score, 4),
                estimated_seconds=limits.seconds_for(
                    card.card_type, is_new=status is DueStatus.NEW
                ),
                reason_codes=reasons,
            )
        )

    considered.sort(key=lambda q: (-q.priority, q.card.uuid.int))
    considered = _interleave(considered, active)

    selected, deferred_count, warnings = _fit(considered, request, active)

    queue = ReviewQueue(
        student_uuid=request.student_uuid,
        cards=selected,
        estimated_minutes=round(
            sum(q.estimated_seconds for q in selected) / 60, 2
        ),
        available_minutes=request.available_minutes,
        new_card_count=sum(1 for q in selected if q.due_status is DueStatus.NEW),
        due_card_count=sum(1 for q in selected if q.due_status is DueStatus.DUE),
        overdue_card_count=sum(
            1 for q in selected if q.due_status is DueStatus.OVERDUE
        ),
        deferred_count=deferred_count,
        topic_distribution=_distribution(selected, by_topic=True),
        course_distribution=_distribution(selected, by_topic=False),
        warnings=warnings,
        generated_at=now,
    )

    logger.info(
        "flashcards.queue_built",
        student_uuid=str(request.student_uuid),
        considered=len(considered),
        selected=len(selected),
        deferred=deferred_count,
        new_cards=queue.new_card_count,
        overdue=queue.overdue_card_count,
        estimated_minutes=queue.estimated_minutes,
        available_minutes=request.available_minutes,
        unreviewable_skipped=skipped_unreviewable,
    )
    return queue


def _fit(
    considered: list[QueuedCard],
    request: ReviewQueueRequest,
    policy: FlashcardPolicy,
) -> tuple[list[QueuedCard], int, list[str]]:
    """Cut the ordered queue down to what the student actually has time for."""
    limits = policy.queue
    warnings: list[str] = []

    max_new = (
        request.max_new_cards
        if request.max_new_cards is not None
        else limits.new_cards_per_session
    )
    max_cards = request.max_cards or limits.maximum_cards_per_session
    budget_seconds = (
        request.available_minutes * 60 if request.available_minutes else None
    )

    selected: list[QueuedCard] = []
    new_taken = 0
    spent = 0

    for queued in considered:
        if len(selected) >= max_cards:
            break
        is_new = queued.due_status is DueStatus.NEW
        if is_new and new_taken >= max_new:
            continue
        if budget_seconds is not None and spent + queued.estimated_seconds > (
            budget_seconds
        ):
            # A card that does not fit is skipped rather than ending the queue:
            # a short factual card may still fit where a long application card
            # did not.
            continue
        selected.append(queued)
        spent += queued.estimated_seconds
        if is_new:
            new_taken += 1

    deferred = len(considered) - len(selected)
    if deferred:
        warnings.append(f"deferred_cards:{deferred}")
    if budget_seconds is not None and not selected and considered:
        warnings.append("no_card_fits_available_time")
    return selected, deferred, warnings


def _distribution(cards: list[QueuedCard], by_topic: bool) -> dict[str, int]:
    counts: dict[str, int] = {}
    for queued in cards:
        if by_topic:
            key = queued.card.topic_title or str(queued.card.topic_uuid or "untopiced")
        else:
            key = str(queued.card.course_uuid or "uncoursed")
        counts[key] = counts.get(key, 0) + 1
    return counts


def remaining_after(
    queue: ReviewQueue, completed_card_uuids: list[UUID]
) -> list[QueuedCard]:
    """What is left of a queue after an interrupted session.

    A dropped connection costs the student nothing they already submitted: the
    reviews are Laravel's, and the queue is rebuilt from what remains rather
    than restarted.
    """
    done = set(completed_card_uuids)
    return [q for q in queue.cards if q.card.uuid not in done]
