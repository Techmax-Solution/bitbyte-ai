"""Spaced retrieval scheduling."""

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
    """FSRS-5, with the published default weights."""

    def __init__(self, parameters: SchedulerParameters | None = None) -> None:
        self.parameters = parameters or get_policy().scheduler

    @property
    def version(self) -> str:
        return SCHEDULER_VERSION

    # --- memory model ------------------------------------------------------------

    def retrievability(self, elapsed_days: float, stability: float) -> float:
        """Probability of recall after this long, given this stability."""
        if stability <= 0:
            return 0.0
        parameters = self.parameters
        return (1 + parameters.factor * max(0.0, elapsed_days) / stability) ** (
            parameters.decay
        )

    def interval_for(self, stability: float, context: ReviewContext) -> float:
        """Days until recall probability reaches the requested retention."""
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
        """How the card's resistance changes."""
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
        """Stability gained by a successful recall."""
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
        """Stability left after a failure."""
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
        """A second look at the same card in the same sitting."""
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
        """Work out when this card comes back, and record what changed."""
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
        """Which lifecycle state the card lands in, and for how long."""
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
    """Minutes expressed in days, the unit intervals are carried in."""
    return value / (24 * 60)


def _as_utc(moment: datetime) -> datetime:
    """Every instant is stored and compared in UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def get_scheduler(policy: FlashcardPolicy | None = None) -> Scheduler:
    """The configured scheduler."""
    active = policy or get_policy()
    return FSRSScheduler(active.scheduler)
