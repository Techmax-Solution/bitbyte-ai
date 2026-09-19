"""Review queue and mission acceptance tests.

The specification's mandatory cases for building a review session, plus the
cross-course mission simulation.

The constraint under all of them is the same: Phase 4 said ten minutes, and a
queue that cannot be finished in ten minutes makes the whole plan untrustworthy
after about a week.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from app.flashcards.policy import get_policy
from app.flashcards.queue import build_queue, remaining_after
from app.flashcards.review import resume_session, submit_in_session
from app.flashcards.schemas import (
    CardStatus,
    CardType,
    DueStatus,
    ReviewQueueRequest,
    ReviewRating,
    ReviewSessionState,
    ReviewSubmission,
    SchedulerState,
)
from tests.flashcard_fixtures import BASE_TIME, card, review_state

POLICY = get_policy()


def due_card(
    *,
    topic: str = "INNER JOIN",
    topic_uuid=None,
    course_uuid=None,
    overdue_days: float = 1.0,
    interval_days: float = 7.0,
    lapses: int = 0,
    card_type: CardType = CardType.FACTUAL,
    status: CardStatus = CardStatus.ACTIVE,
):
    """A card past its due date, with the state to match."""
    subject = card(
        topic_title=topic,
        topic_uuid=topic_uuid or uuid4(),
        course_uuid=course_uuid or uuid4(),
        card_type=card_type,
        status=status,
    )
    state = review_state(
        subject.uuid,
        due_at=BASE_TIME - timedelta(days=overdue_days),
        interval_days=interval_days,
        lapse_count=lapses,
        topic_uuid=subject.topic_uuid,
        course_uuid=subject.course_uuid,
    )
    return subject, state


def new_card(**kwargs):
    """A card the student has never seen."""
    subject = card(**kwargs)
    state = review_state(
        subject.uuid,
        state="new",
        due_at=None,
        interval_days=0.0,
        review_count=0,
        last_reviewed_at=None,
        topic_uuid=subject.topic_uuid,
        course_uuid=subject.course_uuid,
    )
    return subject, state


def request(pairs, **kwargs):
    return ReviewQueueRequest(
        student_uuid=uuid4(),
        now=BASE_TIME,
        cards=[c for c, _ in pairs],
        states=[s for _, s in pairs],
        **kwargs,
    )


# --- Test 22: the time budget -----------------------------------------------------


def test_fifty_due_cards_do_not_fill_a_ten_minute_activity() -> None:
    """Phase 4 allocated ten minutes. The queue respects that."""
    pairs = [due_card(overdue_days=1 + n * 0.1) for n in range(50)]
    queue = build_queue(request(pairs, available_minutes=10))

    assert queue.card_count > 0
    assert queue.card_count < 50
    assert queue.estimated_minutes <= 10
    assert queue.deferred_count == 50 - queue.card_count
    assert any(w.startswith("deferred_cards:") for w in queue.warnings)


def test_the_queue_never_exceeds_an_explicit_card_limit() -> None:
    pairs = [due_card(overdue_days=1 + n * 0.1) for n in range(30)]
    queue = build_queue(request(pairs, max_cards=7))
    assert queue.card_count == 7


def test_an_estimate_accounts_for_the_kind_of_card() -> None:
    """An application card takes longer than a factual one."""
    factual = [due_card(card_type=CardType.FACTUAL)]
    application = [due_card(card_type=CardType.APPLICATION)]

    quick = build_queue(request(factual))
    slow = build_queue(request(application))
    assert slow.estimated_minutes > quick.estimated_minutes


# --- Test 23: the new-card limit --------------------------------------------------


def test_new_cards_are_rationed() -> None:
    """Thirty new cards at once is a first session nobody finishes."""
    pairs = [new_card() for _ in range(30)]
    queue = build_queue(request(pairs, max_new_cards=5))

    assert queue.new_card_count == 5
    assert queue.card_count == 5
    assert queue.deferred_count == 25


def test_the_default_new_card_limit_applies_when_none_is_given() -> None:
    pairs = [new_card() for _ in range(30)]
    queue = build_queue(request(pairs))
    assert queue.new_card_count == POLICY.queue.new_cards_per_session


def test_due_reviews_come_before_new_cards() -> None:
    """Knowledge already built is cheap to keep and expensive to rebuild."""
    pairs = [due_card(overdue_days=3) for _ in range(5)]
    pairs += [new_card() for _ in range(5)]

    queue = build_queue(request(pairs, max_cards=5))
    assert queue.new_card_count == 0
    assert queue.due_card_count + queue.overdue_card_count == 5


# --- Test 24: interruption --------------------------------------------------------


def test_an_interrupted_session_resumes_with_what_is_left() -> None:
    """Six of ten done, connection drops: six are kept and four remain."""
    pairs = [due_card(overdue_days=1 + n * 0.1) for n in range(10)]
    queue = build_queue(request(pairs, max_cards=10))
    assert queue.card_count == 10

    session = ReviewSessionState(student_uuid=uuid4(), queue=queue)
    states = {state.card_uuid: state for _, state in pairs}

    for index in range(6):
        subject = queue.cards[index].card
        session, outcome = submit_in_session(
            session,
            states[subject.uuid],
            ReviewSubmission(
                card_uuid=subject.uuid,
                rating=ReviewRating.GOOD,
                reviewed_at=BASE_TIME,
                review_session_uuid=session.session_uuid,
            ),
            card=subject,
        )
        assert outcome.duplicate is False

    assert len(session.completed_card_uuids) == 6

    resumed, progress = resume_session(session)
    assert len(resumed.remaining_card_uuids) == 4
    assert progress.card_index == 6
    assert progress.total_cards == 10
    assert len(remaining_after(queue, session.completed_card_uuids)) == 4


def test_a_retry_inside_a_session_does_not_advance_it() -> None:
    """Idempotency has to hold at the session level too."""
    pairs = [due_card(overdue_days=1)]
    queue = build_queue(request(pairs))
    session = ReviewSessionState(student_uuid=uuid4(), queue=queue)
    subject, state = pairs[0]

    submission = ReviewSubmission(
        card_uuid=subject.uuid,
        rating=ReviewRating.GOOD,
        reviewed_at=BASE_TIME,
        review_session_uuid=session.session_uuid,
    )

    session, first = submit_in_session(session, state, submission, card=subject)
    session, retry = submit_in_session(session, first.state, submission, card=subject)

    assert first.duplicate is False
    assert retry.duplicate is True
    assert len(session.completed_card_uuids) == 1
    assert retry.evidence_events == []


# --- ordering ---------------------------------------------------------------------


def test_the_worst_decayed_cards_come_first() -> None:
    """Ordering by date leaves the most-forgotten cards last."""
    slightly_late, slightly_state = due_card(
        topic="A", overdue_days=1, interval_days=60
    )
    badly_late, badly_state = due_card(topic="B", overdue_days=20, interval_days=5)

    queue = build_queue(
        request([(slightly_late, slightly_state), (badly_late, badly_state)])
    )
    assert queue.cards[0].card.uuid == badly_late.uuid
    assert queue.cards[0].due_status is DueStatus.OVERDUE


def test_a_lapsed_card_outranks_an_equivalent_one() -> None:
    plain, plain_state = due_card(topic="A", overdue_days=2, lapses=0)
    lapsed, lapsed_state = due_card(topic="B", overdue_days=2, lapses=4)

    queue = build_queue(request([(plain, plain_state), (lapsed, lapsed_state)]))
    assert queue.cards[0].card.uuid == lapsed.uuid
    assert "previously_lapsed" in queue.cards[0].reason_codes


def test_one_topic_cannot_fill_the_whole_session() -> None:
    """A backlog in one topic must not starve every other course."""
    crowded_topic = uuid4()
    pairs = [
        due_card(topic="Backlog", topic_uuid=crowded_topic, overdue_days=30)
        for _ in range(12)
    ]
    pairs += [due_card(topic="Other", overdue_days=1) for _ in range(4)]

    queue = build_queue(request(pairs, max_cards=10))
    counts = queue.topic_distribution
    assert counts.get("Other", 0) >= 1, counts
    assert counts.get("Backlog", 0) < queue.card_count


# --- what may not be reviewed -----------------------------------------------------


def test_a_stale_card_never_enters_a_normal_queue() -> None:
    """It has stopped being course-grounded, whatever it still says."""
    stale, stale_state = due_card(status=CardStatus.STALE, overdue_days=5)
    fine, fine_state = due_card(overdue_days=5)

    queue = build_queue(request([(stale, stale_state), (fine, fine_state)]))
    assert [q.card.uuid for q in queue.cards] == [fine.uuid]


def test_invalid_and_archived_cards_are_excluded_too() -> None:
    pairs = [
        due_card(status=CardStatus.INVALID),
        due_card(status=CardStatus.ARCHIVED),
        due_card(status=CardStatus.DELETED),
        due_card(status=CardStatus.DRAFT),
    ]
    assert build_queue(request(pairs)).card_count == 0


def test_a_suspended_card_is_excluded() -> None:
    subject, state = due_card()
    state = state.model_copy(update={"suspended": True})
    assert build_queue(request([(subject, state)])).card_count == 0


def test_a_card_not_yet_due_is_left_alone() -> None:
    subject = card()
    state = review_state(
        subject.uuid,
        due_at=BASE_TIME + timedelta(days=5),
        interval_days=10.0,
    )
    assert build_queue(request([(subject, state)])).card_count == 0


def test_a_learning_step_scheduled_for_later_is_not_shown_now() -> None:
    """A card due in ten minutes is not due now."""
    subject = card()
    state = review_state(
        subject.uuid,
        state="learning",
        due_at=BASE_TIME + timedelta(minutes=10),
        interval_days=0.007,
    )
    assert build_queue(request([(subject, state)])).card_count == 0


# --- scope ------------------------------------------------------------------------


def test_the_queue_respects_a_requested_course_scope() -> None:
    wanted = uuid4()
    pairs = [
        due_card(course_uuid=wanted, topic="Wanted"),
        due_card(course_uuid=uuid4(), topic="Other"),
    ]
    queue = build_queue(request(pairs, course_uuids=[wanted]))

    assert queue.card_count == 1
    assert queue.cards[0].card.course_uuid == wanted


def test_the_queue_respects_a_requested_topic_scope() -> None:
    wanted = uuid4()
    pairs = [
        due_card(topic_uuid=wanted, topic="Wanted"),
        due_card(topic="Other"),
    ]
    queue = build_queue(request(pairs, topic_uuids=[wanted]))
    assert queue.card_count == 1


# --- the mission simulation -------------------------------------------------------


def test_a_fifteen_minute_mission_across_seven_courses_stays_feasible() -> None:
    """The specification's mission simulation.

    Seven courses, plenty due, fifteen minutes. Phase 6 returns the highest
    priority feasible set and does not quietly expand the activity.
    """
    pairs = []
    courses = [uuid4() for _ in range(7)]
    for index, course_uuid in enumerate(courses):
        for n in range(12):
            pairs.append(
                due_card(
                    topic=f"Course {index} topic {n % 3}",
                    course_uuid=course_uuid,
                    overdue_days=1 + (index * 2) + n * 0.1,
                )
            )

    activity = uuid4()
    queue = build_queue(
        request(pairs, available_minutes=15, mission_activity_uuid=activity)
    )

    assert queue.estimated_minutes <= 15
    assert queue.card_count < len(pairs)
    assert queue.deferred_count > 0
    # More than one course is represented: a mission is not one course's queue.
    assert len(queue.course_distribution) > 1
    # And nothing here invented a longer activity.
    assert queue.available_minutes == 15


def test_the_queue_creates_no_mission_of_its_own() -> None:
    """Phase 4 owns orchestration. Phase 6 fulfils a requirement."""
    pairs = [due_card() for _ in range(3)]
    queue = build_queue(request(pairs, available_minutes=10))

    dumped = queue.model_dump()
    assert "activities" not in dumped
    assert "mission" not in dumped
    assert not hasattr(queue, "activities")


def test_an_empty_due_set_returns_an_empty_queue_not_an_error() -> None:
    queue = build_queue(request([]))
    assert queue.card_count == 0
    assert queue.estimated_minutes == 0
    assert queue.deferred_count == 0


def test_a_budget_too_small_for_any_card_says_so() -> None:
    """Better to report it than to return a card that overruns the activity.

    A new application card is the most expensive thing the queue can offer, so
    a one-minute budget genuinely fits nothing and the honest answer is an
    empty queue with a reason.
    """
    pairs = [new_card(card_type=CardType.APPLICATION)]
    tight = build_queue(request(pairs, available_minutes=1))

    assert tight.card_count == 0
    assert tight.deferred_count == 1
    assert "no_card_fits_available_time" in tight.warnings

    # The same card fits when there is time for it.
    roomy = build_queue(request(pairs, available_minutes=10))
    assert roomy.card_count == 1


def test_new_and_due_counts_are_reported_separately() -> None:
    pairs = [due_card(overdue_days=2) for _ in range(3)]
    pairs += [new_card() for _ in range(3)]
    queue = build_queue(request(pairs, max_cards=10, max_new_cards=3))

    assert queue.new_card_count == 3
    assert queue.due_card_count + queue.overdue_card_count == 3
    assert queue.card_count == 6


def test_a_new_card_is_estimated_to_take_longer() -> None:
    """Meeting material is slower than retrieving it."""
    fresh, fresh_state = new_card()
    known, known_state = due_card()

    new_queue = build_queue(request([(fresh, fresh_state)]))
    known_queue = build_queue(request([(known, known_state)]))
    assert new_queue.cards[0].estimated_seconds > known_queue.cards[0].estimated_seconds


def test_a_card_with_no_stored_state_is_treated_as_new() -> None:
    """Newly generated cards arrive before anything has scheduled them."""
    subject = card()
    queue = build_queue(
        ReviewQueueRequest(
            student_uuid=uuid4(), now=BASE_TIME, cards=[subject], states=[]
        )
    )
    assert queue.card_count == 1
    assert queue.cards[0].due_status is DueStatus.NEW
    assert queue.cards[0].state.state is SchedulerState.NEW


def test_the_queue_is_deterministic() -> None:
    """A student refreshing must not get a reshuffled deck."""
    pairs = [due_card(overdue_days=1 + n * 0.3) for n in range(12)]
    first = build_queue(request(pairs, available_minutes=10))
    second = build_queue(request(pairs, available_minutes=10))

    assert [q.card.uuid for q in first.cards] == [q.card.uuid for q in second.cards]


def test_the_generated_timestamp_is_timezone_aware() -> None:
    queue = build_queue(request([due_card()]))
    assert queue.generated_at is not None
    assert queue.generated_at.tzinfo is not None
    assert queue.generated_at.tzinfo.utcoffset(queue.generated_at) == timedelta(0)


def test_a_queue_built_without_an_explicit_now_uses_the_clock() -> None:
    pairs = [due_card(overdue_days=400)]
    queue = build_queue(
        ReviewQueueRequest(
            student_uuid=uuid4(),
            cards=[pairs[0][0]],
            states=[pairs[0][1]],
        )
    )
    assert queue.card_count == 1
    assert queue.generated_at is not None
    assert queue.generated_at > datetime(2020, 1, 1, tzinfo=UTC)
