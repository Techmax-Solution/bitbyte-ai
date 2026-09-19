"""Submitting a review."""

from __future__ import annotations

from datetime import UTC, datetime

import structlog

from app.flashcards.policy import FlashcardPolicy, get_policy
from app.flashcards.scheduler import Scheduler, get_scheduler
from app.flashcards.schemas import (
    CardStatus,
    Flashcard,
    FlashcardReview,
    FlashcardReviewState,
    ReviewOutcome,
    ReviewProgress,
    ReviewRating,
    ReviewSessionState,
    ReviewSessionSummary,
    ReviewSubmission,
)
from app.tutor.schemas import (
    ContentProvenance,
    CorrectnessState,
    EvidenceEventProposal,
    EvidenceSource,
    EvidenceStrength,
    LearningEvidenceType,
)

logger = structlog.get_logger(__name__)

# A replay guard, not an audit log. The audit log is Laravel's.
MAX_APPLIED_REVIEWS = 20

# The product rule the phase turns on: retrieval practice is real evidence
# and never, by itself, enough to conclude somebody has learned a topic.
MAX_FLASHCARD_STRENGTH = EvidenceStrength.MODERATE


def _correctness(
    rating: ReviewRating, response_correct: bool | None
) -> CorrectnessState:
    """What the rating says about the answer."""
    if response_correct is not None:
        return (
            CorrectnessState.CORRECT if response_correct else CorrectnessState.INCORRECT
        )
    if rating is ReviewRating.AGAIN:
        return CorrectnessState.INCORRECT
    return CorrectnessState.CORRECT


def _strength(
    review: FlashcardReview,
    card: Flashcard | None,
    policy: FlashcardPolicy,
) -> EvidenceStrength:
    """How much this one review is worth."""
    if review.rating is ReviewRating.AGAIN:
        # Evidence of a gap, not of knowledge, and why the card comes back sooner.
        return EvidenceStrength.WEAK

    if review.same_session_repeat:
        # Short-term memory. It says nothing about next week.
        return EvidenceStrength.NONE

    elapsed = review.elapsed_hours
    if elapsed is None:
        # First ever sighting. The student may simply have known it already.
        return EvidenceStrength.WEAK

    if elapsed >= policy.evidence.delayed_retrieval_hours:
        strength = EvidenceStrength.MODERATE
    else:
        strength = EvidenceStrength.WEAK

    # Badly-read material cannot back a strong claim about understanding.
    if card is not None and any(ref.is_low_confidence for ref in card.source_refs):
        strength = EvidenceStrength.WEAK

    return strength


def _validity(card: Flashcard | None) -> str:
    """Whether this observation counts as evidence about the course."""
    if card is None:
        return "valid"
    if card.provenance_type in {
        ContentProvenance.SUPPLEMENTARY,
        ContentProvenance.STUDENT_CREATED,
    }:
        return "provisional"
    if card.status is not CardStatus.ACTIVE:
        return "provisional"
    return "valid"


def build_evidence_event(
    review: FlashcardReview,
    state: FlashcardReviewState,
    card: Flashcard | None = None,
    policy: FlashcardPolicy | None = None,
) -> EvidenceEventProposal:
    """One retrieval observation, offered to Phase 8."""
    active = policy or get_policy()
    strength = _strength(review, card, active)

    return EvidenceEventProposal(
        student_uuid=state.student_uuid,
        course_uuid=state.course_uuid,
        topic_uuid=state.topic_uuid,
        session_uuid=review.review_session_uuid or review.uuid,
        step_uuid=None,
        evidence_type=LearningEvidenceType.FLASHCARD_REVIEW,
        evidence_source=EvidenceSource.FLASHCARD_REVIEW,
        interaction_type=None,
        correctness=_correctness(review.rating, review.response_correct),
        strength=strength,
        difficulty=card.difficulty.value if card is not None else "medium",
        attempt_count=state.review_count,
        # Independent retrieval. Same-sitting repeats are not.
        independent=(
            not review.hint_used
            and not review.same_session_repeat
            and review.rating is not ReviewRating.AGAIN
        ),
        source_quality=_source_quality(card),
        occurred_at=review.reviewed_at,
        validity=_validity(card),
        metadata={
            "rating": review.rating.label,
            "card_uuid": str(review.card_uuid),
            "card_type": card.card_type.value if card is not None else "unknown",
            "same_session_repeat": str(review.same_session_repeat).lower(),
            "elapsed_hours": (
                f"{review.elapsed_hours:.2f}"
                if review.elapsed_hours is not None
                else ""
            ),
            "previous_interval_days": f"{review.previous_interval_days:.4f}",
            "new_interval_days": f"{review.new_interval_days:.4f}",
            "review_count": str(state.review_count),
            "lapse_count": str(state.lapse_count),
            "scheduler_version": review.scheduler_version,
            "context": review.context.value,
        },
    )


def _source_quality(card: Flashcard | None) -> str:
    """The weakest reliability among the card's sources."""
    if card is None or not card.source_refs:
        return "unknown"
    order = {"unusable": 0, "low": 1, "medium": 2, "high": 3}
    return min(
        (ref.reliability for ref in card.source_refs),
        key=lambda band: order.get(band, 3),
    )


def submit_review(
    state: FlashcardReviewState,
    submission: ReviewSubmission,
    card: Flashcard | None = None,
    scheduler: Scheduler | None = None,
    policy: FlashcardPolicy | None = None,
) -> ReviewOutcome:
    """Apply one rating, once."""
    active = policy or get_policy()
    engine = scheduler or get_scheduler(active)

    if submission.review_uuid in state.applied_review_uuids:
        logger.info(
            "flashcards.review_duplicate_ignored",
            card_uuid=str(state.card_uuid),
            review_uuid=str(submission.review_uuid),
        )
        return ReviewOutcome(state=state, duplicate=True)

    decision = engine.schedule(state, submission)
    updated = decision.state

    applied = [*state.applied_review_uuids, submission.review_uuid]
    updated = updated.model_copy(
        update={"applied_review_uuids": applied[-MAX_APPLIED_REVIEWS:]}
    )

    event = build_evidence_event(decision.review, updated, card, active)

    logger.info(
        "flashcards.review_applied",
        card_uuid=str(state.card_uuid),
        rating=submission.rating.label,
        interval_days=round(decision.interval_days, 4),
        evidence_strength=event.strength.value,
        independent=event.independent,
        same_session=decision.review.same_session_repeat,
    )
    return ReviewOutcome(
        state=updated,
        review=decision.review,
        evidence_events=[event],
    )


def submit_in_session(
    session: ReviewSessionState,
    state: FlashcardReviewState,
    submission: ReviewSubmission,
    card: Flashcard | None = None,
    scheduler: Scheduler | None = None,
    policy: FlashcardPolicy | None = None,
) -> tuple[ReviewSessionState, ReviewOutcome]:
    """Apply one rating inside a running session, and report progress."""
    active = policy or get_policy()
    if submission.review_uuid in session.applied_review_uuids:
        outcome = ReviewOutcome(
            state=state,
            duplicate=True,
            progress=_progress(session, active),
        )
        return session, outcome

    outcome = submit_review(state, submission, card, scheduler, active)
    if outcome.duplicate:
        outcome.progress = _progress(session, active)
        return session, outcome

    completed = list(session.completed_card_uuids)
    if submission.card_uuid not in completed:
        completed.append(submission.card_uuid)

    updated_session = session.model_copy(
        update={
            "completed_card_uuids": completed,
            "applied_review_uuids": [
                *session.applied_review_uuids,
                submission.review_uuid,
            ],
        }
    )
    outcome.progress = _progress(updated_session, active)
    return updated_session, outcome


def _progress(
    session: ReviewSessionState, policy: FlashcardPolicy
) -> ReviewProgress:
    """Where the student is, without a countdown."""
    total = session.queue.card_count
    done = len(session.completed_card_uuids)
    remaining = [
        queued
        for queued in session.queue.cards
        if queued.card.uuid not in set(session.completed_card_uuids)
    ]
    seconds = sum(queued.estimated_seconds for queued in remaining)
    return ReviewProgress(
        card_index=min(done, total),
        total_cards=total,
        estimated_remaining_minutes=round(seconds / 60, 2),
    )


def summarise_session(
    session: ReviewSessionState,
    reviews: list[FlashcardReview],
    states: list[FlashcardReviewState] | None = None,
    events: list[EvidenceEventProposal] | None = None,
    cards: list[Flashcard] | None = None,
) -> ReviewSessionSummary:
    """How the session went."""
    by_rating = {rating: 0 for rating in ReviewRating}
    for review in reviews:
        by_rating[review.rating] += 1

    titles = {
        card.uuid: (card.topic_title or str(card.topic_uuid or ""))
        for card in (cards or [])
    }
    weak = sorted(
        {
            titles.get(review.card_uuid, "")
            for review in reviews
            if review.rating in {ReviewRating.AGAIN, ReviewRating.HARD}
        }
        - {""}
    )

    due_dates = [
        state.due_at for state in (states or []) if state.due_at is not None
    ]
    remaining = len(session.remaining_card_uuids)

    summary = ReviewSessionSummary(
        session_uuid=session.session_uuid,
        cards_reviewed=len(reviews),
        again_count=by_rating[ReviewRating.AGAIN],
        hard_count=by_rating[ReviewRating.HARD],
        good_count=by_rating[ReviewRating.GOOD],
        easy_count=by_rating[ReviewRating.EASY],
        cards_remaining=remaining,
        completed=remaining == 0,
        weak_concepts=weak,
        next_due_earliest=min(due_dates) if due_dates else None,
        next_due_latest=max(due_dates) if due_dates else None,
        evidence_events=list(events or []),
    )

    logger.info(
        "flashcards.session_summarised",
        session_uuid=str(session.session_uuid),
        reviewed=summary.cards_reviewed,
        remaining=remaining,
        again=summary.again_count,
        hard=summary.hard_count,
        good=summary.good_count,
        easy=summary.easy_count,
    )
    return summary


def resume_session(
    session: ReviewSessionState,
) -> tuple[ReviewSessionState, ReviewProgress]:
    """Pick up an interrupted session."""
    progress = _progress(session, get_policy())
    logger.info(
        "flashcards.session_resumed",
        session_uuid=str(session.session_uuid),
        completed=len(session.completed_card_uuids),
        remaining=len(session.remaining_card_uuids),
    )
    return session, progress


def initial_states_for(
    cards: list[Flashcard], student_uuid=None, scheduler: Scheduler | None = None
) -> list[FlashcardReviewState]:
    """Fresh schedule state for newly generated cards."""
    engine = scheduler or get_scheduler()
    return [
        engine.initial_state(
            card.uuid,
            student_uuid=student_uuid or card.student_uuid,
            topic_uuid=card.topic_uuid,
            course_uuid=card.course_uuid,
        )
        for card in cards
    ]


def now_utc() -> datetime:
    return datetime.now(UTC)
