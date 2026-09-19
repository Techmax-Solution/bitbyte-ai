"""Spaced retrieval scheduling.

When a card comes back, decided by arithmetic.

No model is involved and none should be. Asking a language model when to
reschedule a card would make the answer non-reproducible, unexplainable to a
student who asks why they are seeing something again, and impossible to test.
The interval is a function of four things - the card's current state, the
rating, the time, and a fixed parameter set - and the same four inputs must
always give the same answer.

**The algorithm is FSRS.** It models memory with two quantities rather than one
multiplier. *Stability* is how many days until recall probability falls to the
target; *difficulty* is how resistant this particular card is to gaining
stability. Both are properties of one card for one student. The alternative -
SM-2's single ease factor - cannot distinguish a card that is hard from a card
that is merely new, and schedules both the same way.

Two behaviours are worth stating because they are what make the schedule
believable:

- **A failure does not postpone a card by days.** Learning and relearning steps
  are measured in minutes, so a card the student just got wrong comes back in
  the same sitting and then re-enters the long interval track.
- **Intervals are never zero, negative or random.** The floor is a day for a
  graduated card, the ceiling is configurable, and nothing in here calls a
  random number generator.

Everything is behind `Scheduler`, and every result carries `scheduler_version`.
When the weights are refitted or the algorithm replaced, old reviews stay
explainable under the version that produced them and history is migrated
deliberately rather than deleted.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Protocol

import structlog

from app.flashcards.policy import (
    FlashcardPolicy,
    SchedulerParameters,
    get_policy,
)
from app.flashcards.schemas import (
    SCHEDULER_VERSION,
    FlashcardReview,
    FlashcardReviewState,
    ReviewContext,
    ReviewRating,
    ReviewSubmission,
    ScheduleDecision,
    SchedulerState,
)

logger = structlog.get_logger(__name__)


class Scheduler(Protocol):
    """Anything that can say when a card should come back."""

    @property
    def version(self) -> str: ...

    def schedule(
        self,
        state: FlashcardReviewState,
        submission: ReviewSubmission,
    ) -> ScheduleDecision: ...

    def initial_state(
        self, card_uuid, student_uuid=None, topic_uuid=None, course_uuid=None
    ) -> FlashcardReviewState: ...


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class FSRSScheduler:
    """FSRS-5, with the published default weights.

    The formulae are the reference ones. They are reproduced here rather than
    taken from a dependency because the whole algorithm is forty lines of
    arithmetic, and a scheduler this product's correctness depends on is worth
    being able to read, test and version in place.
    """

    def __init__(self, parameters: SchedulerParameters | None = None) -> None:
        self.parameters = parameters or get_policy().scheduler

    @property
    def version(self) -> str:
        return SCHEDULER_VERSION

    # --- memory model ------------------------------------------------------------

    def retrievability(self, elapsed_days: float, stability: float) -> float:
        """Probability of recall after this long, given this stability.

        The forgetting curve. At elapsed == stability it returns the target
        retention, which is what stability means.
        """
        if stability <= 0:
            return 0.0
        parameters = self.parameters
        return (1 + parameters.factor * max(0.0, elapsed_days) / stability) ** (
            parameters.decay
        )

    def interval_for(self, stability: float, context: ReviewContext) -> float:
        """Days until recall probability reaches the requested retention.

        Inverting the forgetting curve. The context multiplier compresses this
        when an exam is close, because a card scheduled for after the exam is a
        card that never comes back.
        """
        parameters = self.parameters
        raw = (stability / parameters.factor) * (
            parameters.requested_retention ** (1 / parameters.decay) - 1
        )
        scaled = raw * parameters.interval_multiplier(context)
        return _clamp(
            scaled,
            parameters.minimum_review_interval_days,
            parameters.maximum_interval_days,
        )

    # --- initial state -----------------------------------------------------------

    def _initial_stability(self, rating: ReviewRating) -> float:
        weights = self.parameters.weights
        return max(0.1, weights[int(rating) - 1])

    def _initial_difficulty(self, rating: ReviewRating) -> float:
        weights = self.parameters.weights
        value = weights[4] - math.exp(weights[5] * (int(rating) - 1)) + 1
        return _clamp(
            value,
            self.parameters.minimum_difficulty,
            self.parameters.maximum_difficulty,
        )

    # --- transitions -------------------------------------------------------------

    def _next_difficulty(self, difficulty: float, rating: ReviewRating) -> float:
        """How the card's resistance changes.

        Includes FSRS's mean reversion towards the difficulty an Easy first
        answer would have implied, which stops a long run of Good answers
        driving difficulty to an extreme it cannot come back from.
        """
        weights = self.parameters.weights
        delta = difficulty - weights[6] * (int(rating) - 3)
        target = self._initial_difficulty(ReviewRating.EASY)
        reverted = weights[7] * target + (1 - weights[7]) * delta
        return _clamp(
            reverted,
            self.parameters.minimum_difficulty,
            self.parameters.maximum_difficulty,
        )

    def _stability_after_success(
        self, difficulty: float, stability: float, retrievability: float,
        rating: ReviewRating,
    ) -> float:
        """Stability gained by a successful recall.

        The gain is largest when retrievability was low - remembering something
        you had nearly forgotten is worth more than remembering something you
        saw an hour ago. That property is the whole reason spaced repetition
        works, and it falls out of the `exp(w10 * (1 - R))` term.
        """
        weights = self.parameters.weights
        hard_penalty = weights[15] if rating is ReviewRating.HARD else 1.0
        easy_bonus = weights[16] if rating is ReviewRating.EASY else 1.0

        gain = (
            math.exp(weights[8])
            * (11 - difficulty)
            * (stability ** -weights[9])
            * (math.exp(weights[10] * (1 - retrievability)) - 1)
            * hard_penalty
            * easy_bonus
        )
        return max(0.1, stability * (1 + gain))

    def _stability_after_lapse(
        self, difficulty: float, stability: float, retrievability: float
    ) -> float:
        """Stability left after a failure.

        Lower than before, and not reset to zero: a card forgotten after three
        weeks is still better known than one never learned, and treating them
        alike makes every lapse cost the student the whole history of the card.
        """
        weights = self.parameters.weights
        value = (
            weights[11]
            * (difficulty ** -weights[12])
            * ((stability + 1) ** weights[13] - 1)
            * math.exp(weights[14] * (1 - retrievability))
        )
        return max(0.1, min(value, stability))

    def _stability_same_day(
        self, stability: float, rating: ReviewRating
    ) -> float:
        """A second look at the same card in the same sitting.

        Barely moves stability, and that is correct. Seeing a card again ten
        minutes later is not evidence it will be remembered next week, and a
        scheduler that rewarded it would let a student inflate their intervals
        by tapping.
        """
        weights = self.parameters.weights
        return max(
            0.1,
            stability * math.exp(weights[17] * (int(rating) - 3 + weights[18])),
        )

    # --- the public operation ----------------------------------------------------

    def initial_state(
        self, card_uuid, student_uuid=None, topic_uuid=None, course_uuid=None
    ) -> FlashcardReviewState:
        """A card nobody has reviewed yet."""
        return FlashcardReviewState(
            card_uuid=card_uuid,
            student_uuid=student_uuid,
            topic_uuid=topic_uuid,
            course_uuid=course_uuid,
            scheduler_version=self.version,
            state=SchedulerState.NEW,
        )

    def schedule(
        self,
        state: FlashcardReviewState,
        submission: ReviewSubmission,
    ) -> ScheduleDecision:
        """Work out when this card comes back, and record what changed.

        Pure: it reads the state and the submission and returns new values. It
        writes nothing, which is what lets the caller apply idempotency before
        anything is persisted.
        """
        parameters = self.parameters
        rating = submission.rating
        reviewed_at = _as_utc(submission.reviewed_at)

        elapsed_hours = None
        elapsed_days = 0.0
        if state.last_reviewed_at is not None:
            delta = reviewed_at - _as_utc(state.last_reviewed_at)
            elapsed_hours = delta.total_seconds() / 3600
            elapsed_days = max(0.0, delta.total_seconds() / 86400)

        same_session = (
            elapsed_hours is not None
            and elapsed_hours < parameters.same_session_minutes / 60
        )

        if state.is_new and state.review_count == 0:
            stability = self._initial_stability(rating)
            difficulty = self._initial_difficulty(rating)
        else:
            retrievability = self.retrievability(elapsed_days, state.stability)
            difficulty = self._next_difficulty(state.difficulty, rating)
            if same_session:
                stability = self._stability_same_day(state.stability, rating)
            elif rating is ReviewRating.AGAIN:
                stability = self._stability_after_lapse(
                    difficulty, state.stability, retrievability
                )
            else:
                stability = self._stability_after_success(
                    difficulty, state.stability, retrievability, rating
                )

        next_state, interval_days, learning_step = self._advance(
            state, rating, stability, submission.context
        )
        due_at = reviewed_at + timedelta(days=interval_days)

        updated = state.model_copy(
            update={
                "scheduler_version": self.version,
                "state": next_state,
                "due_at": due_at,
                "last_reviewed_at": reviewed_at,
                "review_count": state.review_count + 1,
                "lapse_count": state.lapse_count + (1 if rating.is_lapse else 0),
                "current_interval_days": interval_days,
                "stability": round(stability, 6),
                "difficulty": round(difficulty, 6),
                "learning_step": learning_step,
            }
        )

        review = FlashcardReview(
            uuid=submission.review_uuid,
            review_session_uuid=submission.review_session_uuid,
            card_uuid=state.card_uuid,
            student_uuid=state.student_uuid,
            topic_uuid=state.topic_uuid,
            reviewed_at=reviewed_at,
            rating=rating,
            previous_due_at=state.due_at,
            new_due_at=due_at,
            previous_interval_days=state.current_interval_days,
            new_interval_days=interval_days,
            previous_state=state.state,
            new_state=next_state,
            elapsed_hours=(
                round(elapsed_hours, 4) if elapsed_hours is not None else None
            ),
            same_session_repeat=same_session,
            response_correct=submission.response_correct,
            hint_used=submission.hint_used,
            duration_ms=submission.duration_ms,
            scheduler_version=self.version,
            context=submission.context,
        )

        logger.info(
            "flashcards.scheduled",
            card_uuid=str(state.card_uuid),
            rating=rating.label,
            previous_state=state.state.value,
            new_state=next_state.value,
            interval_days=round(interval_days, 4),
            stability=round(stability, 3),
            difficulty=round(difficulty, 3),
            same_session=same_session,
            scheduler_version=self.version,
        )
        return ScheduleDecision(
            state=updated,
            review=review,
            interval_days=interval_days,
            due_at=due_at,
            scheduler_version=self.version,
        )

    def _advance(
        self,
        state: FlashcardReviewState,
        rating: ReviewRating,
        stability: float,
        context: ReviewContext,
    ) -> tuple[SchedulerState, float, int]:
        """Which lifecycle state the card lands in, and for how long.

        Learning steps are handled separately from the long-interval track
        because they answer a different question. FSRS says when a card will be
        forgotten; learning steps say how to get a card that was just failed
        back in front of the student before the sitting ends.
        """
        parameters = self.parameters
        steps = parameters.learning_steps_minutes
        relearn = parameters.relearning_steps_minutes

        if rating is ReviewRating.AGAIN:
            # Straight back to the front, whatever it was before. A lapse from
            # a long interval is exactly the case relearning exists for.
            return (
                SchedulerState.RELEARNING
                if state.state is SchedulerState.REVIEW
                else SchedulerState.LEARNING,
                _minutes(relearn[0] if state.state is SchedulerState.REVIEW
                         else steps[0]),
                0,
            )

        if state.state in {SchedulerState.NEW, SchedulerState.LEARNING}:
            if rating is ReviewRating.EASY:
                # Nothing to be gained from stepping a card the student already
                # knows through a ten-minute queue.
                return SchedulerState.REVIEW, self.interval_for(stability, context), 0
            next_step = state.learning_step + 1
            if next_step < len(steps):
                return SchedulerState.LEARNING, _minutes(steps[next_step]), next_step
            return SchedulerState.REVIEW, self.interval_for(stability, context), 0

        if state.state is SchedulerState.RELEARNING:
            next_step = state.learning_step + 1
            if rating is not ReviewRating.EASY and next_step < len(relearn):
                return (
                    SchedulerState.RELEARNING,
                    _minutes(relearn[next_step]),
                    next_step,
                )
            return SchedulerState.REVIEW, self.interval_for(stability, context), 0

        return SchedulerState.REVIEW, self.interval_for(stability, context), 0


def _minutes(value: float) -> float:
    """Minutes expressed in days, the unit intervals are carried in.

    One unit throughout means a learning step and a six-month interval compare
    and sum without anyone remembering which is which.
    """
    return value / (24 * 60)


def _as_utc(moment: datetime) -> datetime:
    """Every instant is stored and compared in UTC.

    A naive datetime is treated as UTC rather than as server-local, because
    server-local is a property of wherever this happens to be deployed and
    would quietly move every due date when that changes.
    """
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def get_scheduler(policy: FlashcardPolicy | None = None) -> Scheduler:
    """The configured scheduler.

    The seam a future algorithm plugs into. A second scheduler registers here
    with its own version string; existing review history stays readable because
    every review already records which version wrote it.
    """
    active = policy or get_policy()
    return FSRSScheduler(active.scheduler)
