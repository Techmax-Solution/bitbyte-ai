"""Scheduler and review acceptance tests.

The specification's mandatory cases for spaced retrieval, plus the long-running
simulations that show the intervals behave over a term rather than over one
click.

The simulations matter more than they look. A scheduler can pass every
single-step test and still produce a deck that shows everything every day, or
one that pushes a half-learned card three months out. Those failures only
appear over ninety days, and they are the ones a student actually feels.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from app.flashcards.policy import get_policy
from app.flashcards.review import submit_review, summarise_session
from app.flashcards.scheduler import FSRSScheduler, get_scheduler
from app.flashcards.schemas import (
    SCHEDULER_VERSION,
    ReviewContext,
    ReviewRating,
    ReviewSessionState,
    ReviewSubmission,
    SchedulerState,
)
from app.tutor.schemas import (
    CorrectnessState,
    EvidenceStrength,
    LearningEvidenceType,
)
from tests.flashcard_fixtures import BASE_TIME, card, review_state

SCHEDULER = get_scheduler()


def submit(state, rating, at, **kwargs):
    return SCHEDULER.schedule(
        state,
        ReviewSubmission(
            card_uuid=state.card_uuid, rating=rating, reviewed_at=at, **kwargs
        ),
    )


def mature(card_uuid=None, **kwargs):
    """A card already on a long interval."""
    return review_state(card_uuid or uuid4(), **kwargs)


# --- Test 15: Again ---------------------------------------------------------------


def test_again_brings_a_card_back_in_the_same_sitting() -> None:
    """A card just failed is not a card to postpone for days."""
    state = mature(interval_days=14.0, stability=14.0)
    decision = submit(state, ReviewRating.AGAIN, BASE_TIME)

    assert decision.state.state is SchedulerState.RELEARNING
    assert decision.interval_days < 1.0
    assert decision.interval_days > 0.0
    assert decision.due_at > BASE_TIME
    assert decision.state.lapse_count == state.lapse_count + 1
    assert decision.review.rating is ReviewRating.AGAIN
    assert decision.review.previous_interval_days == 14.0


def test_a_lapse_lowers_stability_without_erasing_it() -> None:
    """A card forgotten after three weeks is still better known than a new one."""
    state = mature(interval_days=21.0, stability=21.0)
    decision = submit(state, ReviewRating.AGAIN, BASE_TIME)

    assert decision.state.stability < state.stability
    assert decision.state.stability > 0


# --- Tests 16-18: Hard, Good, Easy ------------------------------------------------


def test_hard_good_and_easy_produce_increasing_intervals() -> None:
    """The ordering the four buttons promise the student."""
    state = mature(interval_days=10.0, stability=10.0)
    at = BASE_TIME + timedelta(days=10)

    intervals = {
        rating: submit(state, rating, at).interval_days
        for rating in (ReviewRating.HARD, ReviewRating.GOOD, ReviewRating.EASY)
    }

    assert intervals[ReviewRating.HARD] < intervals[ReviewRating.GOOD]
    assert intervals[ReviewRating.GOOD] < intervals[ReviewRating.EASY]
    assert intervals[ReviewRating.AGAIN if False else ReviewRating.HARD] > 0


def test_good_progresses_the_interval_upward() -> None:
    """Normal progression: knowing it means seeing it less often."""
    state = mature(interval_days=10.0, stability=10.0)
    decision = submit(state, ReviewRating.GOOD, BASE_TIME + timedelta(days=10))

    assert decision.interval_days > state.current_interval_days
    assert decision.state.state is SchedulerState.REVIEW


def test_easy_updates_the_schedule_and_nothing_else() -> None:
    """Test 30: one Easy is not mastery.

    It lengthens an interval and emits one weak-to-moderate observation. There
    is no mastery field to set and nothing here sets one.
    """
    state = SCHEDULER.initial_state(uuid4(), student_uuid=uuid4(), topic_uuid=uuid4())
    outcome = submit_review(
        state,
        ReviewSubmission(
            card_uuid=state.card_uuid, rating=ReviewRating.EASY, reviewed_at=BASE_TIME
        ),
    )

    assert outcome.state.state is SchedulerState.REVIEW
    assert outcome.state.current_interval_days > 1.0

    event = outcome.evidence_events[0]
    assert event.evidence_type is LearningEvidenceType.FLASHCARD_REVIEW
    assert event.strength is not EvidenceStrength.STRONG
    dumped = event.model_dump()
    assert not any("mastery" in key for key in dumped)
    # The shared event model carries a score field for Phase 7's marked
    # answers. A self-rated card is not marked, so it stays empty.
    assert event.score is None


def test_no_rating_ever_produces_a_zero_or_negative_interval() -> None:
    """A zero interval means a card due in the past, forever."""
    states = [
        SCHEDULER.initial_state(uuid4()),
        mature(interval_days=1.0, stability=0.5),
        mature(interval_days=200.0, stability=200.0, difficulty=9.9),
        mature(interval_days=3.0, stability=1.0, difficulty=1.0, lapse_count=9),
    ]
    for state in states:
        for rating in ReviewRating:
            for offset in (0, 1, 30, 400):
                decision = submit(
                    state, rating, BASE_TIME + timedelta(days=offset)
                )
                assert decision.interval_days > 0, (state, rating, offset)
                assert decision.due_at > BASE_TIME + timedelta(days=offset - 1)


def test_intervals_are_capped() -> None:
    state = mature(interval_days=300.0, stability=5000.0, difficulty=1.0)
    decision = submit(state, ReviewRating.EASY, BASE_TIME + timedelta(days=300))
    assert decision.interval_days <= get_policy().scheduler.maximum_interval_days


# --- Test 19: same-session success ------------------------------------------------


def test_a_same_session_success_is_recorded_as_such() -> None:
    """Again then Good two minutes later is not delayed retention.

    Both events are kept, and the second is marked so Phase 8 can tell
    immediate relearning from remembering something a week on.
    """
    state = SCHEDULER.initial_state(uuid4(), student_uuid=uuid4())

    first = submit_review(
        state,
        ReviewSubmission(
            card_uuid=state.card_uuid, rating=ReviewRating.AGAIN, reviewed_at=BASE_TIME
        ),
    )
    second = submit_review(
        first.state,
        ReviewSubmission(
            card_uuid=state.card_uuid,
            rating=ReviewRating.GOOD,
            reviewed_at=BASE_TIME + timedelta(minutes=2),
        ),
    )

    assert first.review is not None and second.review is not None
    assert second.review.same_session_repeat is True
    assert second.review.elapsed_hours is not None
    assert second.review.elapsed_hours < 1.0

    event = second.evidence_events[0]
    assert event.strength is EvidenceStrength.NONE
    assert event.independent is False
    assert event.metadata["same_session_repeat"] == "true"


# --- Test 20: delayed success -----------------------------------------------------


def test_a_delayed_success_preserves_the_gap_and_counts_for_more() -> None:
    """The only thing in this phase that demonstrates anything durable."""
    state = mature(
        interval_days=7.0,
        stability=7.0,
        last_reviewed_at=BASE_TIME - timedelta(days=7),
    )
    outcome = submit_review(
        state,
        ReviewSubmission(
            card_uuid=state.card_uuid, rating=ReviewRating.GOOD, reviewed_at=BASE_TIME
        ),
    )

    assert outcome.review is not None
    assert outcome.review.same_session_repeat is False
    assert outcome.review.elapsed_hours == pytest.approx(168.0, abs=0.1)

    event = outcome.evidence_events[0]
    assert event.strength is EvidenceStrength.MODERATE
    assert event.independent is True
    assert event.correctness is CorrectnessState.CORRECT
    assert float(event.metadata["elapsed_hours"]) > 20


def test_flashcard_evidence_never_reaches_strong() -> None:
    """One self-reported success on one question is not mastery."""
    state = mature(
        interval_days=90.0,
        stability=90.0,
        last_reviewed_at=BASE_TIME - timedelta(days=90),
    )
    for rating in (ReviewRating.GOOD, ReviewRating.EASY):
        outcome = submit_review(
            state,
            ReviewSubmission(
                card_uuid=state.card_uuid, rating=rating, reviewed_at=BASE_TIME
            ),
        )
        assert outcome.evidence_events[0].strength is not EvidenceStrength.STRONG


# --- Test 21: idempotency ---------------------------------------------------------


def test_a_retried_submission_does_not_schedule_twice() -> None:
    """A dropped connection must not cost the student three weeks."""
    state = mature(interval_days=7.0, stability=7.0)
    submission = ReviewSubmission(
        card_uuid=state.card_uuid, rating=ReviewRating.GOOD, reviewed_at=BASE_TIME
    )

    first = submit_review(state, submission)
    assert first.duplicate is False
    assert first.review is not None

    retry = submit_review(first.state, submission)

    assert retry.duplicate is True
    assert retry.review is None
    assert retry.evidence_events == []
    assert retry.state.review_count == first.state.review_count
    assert retry.state.due_at == first.state.due_at
    assert retry.state.stability == first.state.stability


def test_a_genuine_second_review_is_not_mistaken_for_a_retry() -> None:
    """Idempotency must not swallow real work."""
    state = mature(interval_days=7.0, stability=7.0)
    first = submit_review(
        state,
        ReviewSubmission(
            card_uuid=state.card_uuid, rating=ReviewRating.GOOD, reviewed_at=BASE_TIME
        ),
    )
    second = submit_review(
        first.state,
        ReviewSubmission(
            card_uuid=state.card_uuid,
            rating=ReviewRating.GOOD,
            reviewed_at=BASE_TIME + timedelta(days=30),
        ),
    )

    assert second.duplicate is False
    assert second.state.review_count == first.state.review_count + 1


def test_the_replay_guard_stays_bounded() -> None:
    """A guard, not an audit log. The audit log is Laravel's."""
    from app.flashcards.review import MAX_APPLIED_REVIEWS

    state = SCHEDULER.initial_state(uuid4(), student_uuid=uuid4())
    at = BASE_TIME
    for _ in range(MAX_APPLIED_REVIEWS + 8):
        at = at + timedelta(days=2)
        state = submit_review(
            state,
            ReviewSubmission(
                card_uuid=state.card_uuid, rating=ReviewRating.GOOD, reviewed_at=at
            ),
        ).state

    assert len(state.applied_review_uuids) == MAX_APPLIED_REVIEWS


# --- Test 28: timezone ------------------------------------------------------------


def test_a_card_due_late_tonight_is_due_today_for_the_student() -> None:
    """Due dates are instants; "due today" is a question about a calendar.

    A card due at 23:30 in Accra is due today for a student in Accra. Comparing
    against server time hides it until the following evening.
    """
    from app.flashcards.queue import due_status
    from app.flashcards.schemas import DueStatus

    subject = card()

    # A card due later tonight, local time, is due today.
    now = datetime(2026, 9, 19, 20, 0, tzinfo=UTC)
    tonight = review_state(
        subject.uuid,
        due_at=datetime(2026, 9, 19, 23, 30, tzinfo=UTC),
        interval_days=7.0,
    )
    assert due_status(subject, tonight, now, "Africa/Accra") is DueStatus.DUE

    # One instant, two students, two answers. 03:00 UTC on the 20th is the
    # small hours of tomorrow in Accra and mid-afternoon of the same day in
    # Auckland, so the Accra student is not shown it tonight and the Auckland
    # student is. A server-UTC comparison gets one of the two wrong.
    tomorrow = review_state(
        subject.uuid,
        due_at=datetime(2026, 9, 20, 3, 0, tzinfo=UTC),
        interval_days=7.0,
    )
    assert due_status(subject, tomorrow, now, "Africa/Accra") is DueStatus.NOT_DUE
    assert due_status(subject, tomorrow, now, "Pacific/Auckland") is DueStatus.DUE


def test_a_naive_timestamp_is_read_as_utc_not_server_local() -> None:
    """Server-local is a property of wherever this is deployed."""
    state = mature(interval_days=7.0, stability=7.0)
    naive = datetime(2026, 9, 19, 9, 0)
    aware = datetime(2026, 9, 19, 9, 0, tzinfo=UTC)

    assert submit(state, ReviewRating.GOOD, naive).due_at == submit(
        state, ReviewRating.GOOD, aware
    ).due_at


# --- Test 29: determinism ---------------------------------------------------------


def test_the_same_inputs_always_produce_the_same_schedule() -> None:
    """No randomness anywhere. A student asking why must get one answer."""
    state = mature(interval_days=12.0, stability=12.0, difficulty=6.2)
    at = BASE_TIME + timedelta(days=12)

    for rating in ReviewRating:
        runs = [submit(state, rating, at) for _ in range(5)]
        assert len({r.interval_days for r in runs}) == 1
        assert len({r.due_at for r in runs}) == 1
        assert len({r.state.stability for r in runs}) == 1
        assert len({r.state.difficulty for r in runs}) == 1


def test_two_scheduler_instances_agree() -> None:
    """Determinism across instances, not merely across calls."""
    state = mature(interval_days=9.0, stability=9.0)
    at = BASE_TIME + timedelta(days=9)

    left = FSRSScheduler().schedule(
        state,
        ReviewSubmission(
            card_uuid=state.card_uuid, rating=ReviewRating.GOOD, reviewed_at=at
        ),
    )
    right = FSRSScheduler().schedule(
        state,
        ReviewSubmission(
            card_uuid=state.card_uuid, rating=ReviewRating.GOOD, reviewed_at=at
        ),
    )
    assert left.interval_days == right.interval_days
    assert left.state.stability == right.state.stability


def test_every_review_records_the_scheduler_that_wrote_it() -> None:
    """An upgrade must not make last term's schedule inexplicable."""
    state = mature()
    decision = submit(state, ReviewRating.GOOD, BASE_TIME)

    assert decision.scheduler_version == SCHEDULER_VERSION
    assert decision.review.scheduler_version == SCHEDULER_VERSION
    assert decision.state.scheduler_version == SCHEDULER_VERSION


# --- review context ---------------------------------------------------------------


def test_revision_context_compresses_intervals() -> None:
    """A card scheduled for after the exam never comes back."""
    state = mature(interval_days=20.0, stability=20.0)
    at = BASE_TIME + timedelta(days=20)

    normal = submit(state, ReviewRating.GOOD, at, context=ReviewContext.NORMAL)
    revision = submit(state, ReviewRating.GOOD, at, context=ReviewContext.REVISION)
    final = submit(
        state, ReviewRating.GOOD, at, context=ReviewContext.FINAL_PREPARATION
    )

    assert final.interval_days < revision.interval_days < normal.interval_days
    assert final.interval_days > 0


# --- the simulations --------------------------------------------------------------


def simulate(pattern, days: int = 90, cards: int = 30):
    """Run a deck through a term, reviewing whatever is due each day.

    `pattern` chooses a rating per review, so a student who mostly presses Good
    and one who frequently presses Again can be compared over the same ninety
    days rather than over one click.
    """
    states = [SCHEDULER.initial_state(uuid4()) for _ in range(cards)]
    reviews = 0
    lapses = 0
    introduced = 0
    per_day: list[int] = []

    for day in range(days):
        at = BASE_TIME + timedelta(days=day, hours=9)
        seen_today = 0

        # Introduce up to the daily new-card limit.
        for state in states:
            if introduced >= cards:
                break
            if state.due_at is None and seen_today < 5:
                rating = pattern(state, day)
                decision = SCHEDULER.schedule(
                    state,
                    ReviewSubmission(
                        card_uuid=state.card_uuid, rating=rating, reviewed_at=at
                    ),
                )
                states[states.index(state)] = decision.state
                introduced += 1
                reviews += 1
                seen_today += 1
                lapses += 1 if rating is ReviewRating.AGAIN else 0

        for index, state in enumerate(states):
            if state.due_at is None or state.due_at > at:
                continue
            rating = pattern(state, day)
            decision = SCHEDULER.schedule(
                state,
                ReviewSubmission(
                    card_uuid=state.card_uuid, rating=rating, reviewed_at=at
                ),
            )
            states[index] = decision.state
            reviews += 1
            seen_today += 1
            lapses += 1 if rating is ReviewRating.AGAIN else 0

        per_day.append(seen_today)

    return states, reviews, lapses, per_day


ALWAYS_GOOD = lambda state, day: ReviewRating.GOOD  # noqa: E731
ALWAYS_EASY = lambda state, day: ReviewRating.EASY  # noqa: E731
MOSTLY_AGAIN = lambda state, day: (  # noqa: E731
    ReviewRating.AGAIN if state.review_count % 3 != 2 else ReviewRating.GOOD
)
HARD_AND_GOOD = lambda state, day: (  # noqa: E731
    ReviewRating.HARD if state.review_count % 2 == 0 else ReviewRating.GOOD
)


def test_a_steady_student_sees_cards_less_and_less_often() -> None:
    """Student A: mostly Good. Intervals should grow substantially."""
    states, reviews, lapses, per_day = simulate(ALWAYS_GOOD)

    assert lapses == 0
    assert all(s.current_interval_days > 0 for s in states)
    assert all(s.state is SchedulerState.REVIEW for s in states)
    # Ninety days of thirty cards should not cost hundreds of reviews.
    assert reviews < 30 * 12
    assert max(s.current_interval_days for s in states) > 20


def test_an_easy_deck_does_not_come_back_every_day() -> None:
    """Student D: mostly Easy. The whole point is fewer reviews."""
    states, reviews, _, per_day = simulate(ALWAYS_EASY)

    assert all(s.current_interval_days >= 7 for s in states)
    assert reviews < 30 * 6
    # No day should require reviewing the whole deck.
    assert max(per_day) <= 30


def test_a_struggling_student_sees_difficult_cards_sooner() -> None:
    """Student B: frequent Again. Intervals must stay short, not collapse."""
    steady, _, _, _ = simulate(ALWAYS_GOOD)
    struggling, reviews, lapses, _ = simulate(MOSTLY_AGAIN)

    assert lapses > 0
    steady_mean = sum(s.current_interval_days for s in steady) / len(steady)
    struggling_mean = sum(
        s.current_interval_days for s in struggling
    ) / len(struggling)

    assert struggling_mean < steady_mean
    assert all(s.current_interval_days > 0 for s in struggling)
    # Repeated failure means more reviews, which is the scheduler working.
    assert reviews > 30


def test_a_mixed_student_lands_between_the_two() -> None:
    """Student C: Hard and Good alternating."""
    steady, _, _, _ = simulate(ALWAYS_GOOD)
    mixed, _, _, _ = simulate(HARD_AND_GOOD)
    struggling, _, _, _ = simulate(MOSTLY_AGAIN)

    def mean(states):
        return sum(s.current_interval_days for s in states) / len(states)

    assert mean(struggling) < mean(mixed) < mean(steady)


def test_repeated_lapses_raise_difficulty_and_shorten_scheduling() -> None:
    """A card that keeps being forgotten must keep coming back."""
    state = SCHEDULER.initial_state(uuid4())
    at = BASE_TIME
    difficulties = []

    for _ in range(6):
        decision = submit(state, ReviewRating.AGAIN, at)
        state = decision.state
        difficulties.append(state.difficulty)
        at = at + timedelta(days=1)

    assert difficulties == sorted(difficulties)
    assert state.difficulty > 7.0
    assert state.lapse_count == 6
    assert state.current_interval_days > 0


def test_the_simulations_never_produce_an_invalid_state() -> None:
    """The property that matters across every pattern."""
    for pattern in (ALWAYS_GOOD, ALWAYS_EASY, MOSTLY_AGAIN, HARD_AND_GOOD):
        states, _, _, _ = simulate(pattern, days=90, cards=30)
        for state in states:
            assert state.current_interval_days > 0
            assert state.stability > 0
            assert 1.0 <= state.difficulty <= 10.0
            assert state.due_at is not None
            assert state.review_count > 0


# --- session summary --------------------------------------------------------------


def test_a_session_summary_counts_rather_than_scores() -> None:
    """Test 25 of the review flow: no mastery in the summary."""
    from app.flashcards.schemas import ReviewQueue

    subject = card()
    session = ReviewSessionState(
        student_uuid=uuid4(),
        queue=ReviewQueue(student_uuid=uuid4(), cards=[]),
    )
    state = mature(subject.uuid, topic_uuid=subject.topic_uuid)

    reviews = []
    for rating in (ReviewRating.AGAIN, ReviewRating.HARD, ReviewRating.GOOD):
        outcome = submit_review(
            state,
            ReviewSubmission(
                card_uuid=subject.uuid, rating=rating, reviewed_at=BASE_TIME
            ),
            card=subject,
        )
        reviews.append(outcome.review)

    summary = summarise_session(session, reviews, cards=[subject])

    assert summary.cards_reviewed == 3
    assert summary.again_count == 1
    assert summary.hard_count == 1
    assert summary.good_count == 1
    assert summary.easy_count == 0
    assert subject.topic_title in summary.weak_concepts

    dumped = summary.model_dump()
    assert not any("mastery" in key or "score" in key for key in dumped)
