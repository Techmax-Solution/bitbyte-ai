"""Flashcard quality metrics.

Two numbers matter more than the rest, and both are ones a system inclined to
flatter itself would leave uncomputed.

**`unsupported_card_rate`** is the fraction of published cards whose answer is
not present in the source they cite. It is zero today by construction, because
every candidate is read out of a sentence rather than written. Measuring it
anyway is the point: the moment a model is allowed to phrase the questions,
this is the number that moves, and a metric added only after the failure it
detects is a metric nobody trusts.

**`blocked_rate`** is the fraction of topics that produced no cards. A high
value is not a failure of the generator. It is an accurate description of a
course whose materials are thin, and the correct response is to ask the student
for more material rather than to loosen the gate until the number improves.
That is worth stating explicitly, because the temptation to tune it is exactly
how a product starts inventing content.

The rejection mix is the operational metric. A sudden shift - duplicates
climbing, or source support collapsing - says something changed upstream in
extraction or retrieval, and says it before a student notices the deck got
worse.

No card text and no student answers are recorded here. Counts and rates carry
everything the metrics need.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from app.flashcards.schemas import (
    CardStatus,
    Flashcard,
    FlashcardReview,
    FlashcardReviewState,
    GenerationResult,
    GenerationStatus,
    RejectionReason,
    ReviewQueue,
    ReviewRating,
    ValidationOutcome,
)
from app.tutor.concepts import stems
from app.tutor.evidence import TopicEvidence
from app.tutor.schemas import ContentProvenance, EvidenceStrength

logger = structlog.get_logger(__name__)


@dataclass
class GenerationMetrics:
    """Measurements over one or more generation runs."""

    topics: int = 0
    topics_blocked: int = 0
    candidates: int = 0
    cards_accepted: int = 0
    cards_rejected: int = 0
    cards_needing_review: int = 0
    cards_unsupported: int = 0
    cards_without_citation: int = 0

    rejection_reasons: dict[str, int] = field(default_factory=dict)
    blocked_statuses: dict[str, int] = field(default_factory=dict)
    type_distribution: dict[str, int] = field(default_factory=dict)
    cards_per_topic: list[int] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        """Share of candidates that became cards.

        Low is not bad. The gate exists to reject, and a run that published two
        of nine candidates is describing material that supports two good cards.
        """
        if not self.candidates:
            return 0.0
        return round(self.cards_accepted / self.candidates, 4)

    @property
    def unsupported_card_rate(self) -> float:
        """The grounding invariant, as a number. Zero is the only value."""
        if not self.cards_accepted:
            return 0.0
        return round(self.cards_unsupported / self.cards_accepted, 4)

    @property
    def uncited_card_rate(self) -> float:
        if not self.cards_accepted:
            return 0.0
        return round(self.cards_without_citation / self.cards_accepted, 4)

    @property
    def blocked_rate(self) -> float:
        if not self.topics:
            return 0.0
        return round(self.topics_blocked / self.topics, 4)

    @property
    def duplicate_rate(self) -> float:
        """Share of candidates rejected as equivalent to something existing."""
        if not self.candidates:
            return 0.0
        duplicates = self.rejection_reasons.get(RejectionReason.DUPLICATE.value, 0)
        return round(duplicates / self.candidates, 4)

    @property
    def mean_cards_per_topic(self) -> float:
        taught = [count for count in self.cards_per_topic if count]
        if not taught:
            return 0.0
        return round(sum(taught) / len(taught), 2)

    def as_dict(self) -> dict:
        return {
            "topics": self.topics,
            "topics_blocked": self.topics_blocked,
            "blocked_rate": self.blocked_rate,
            "candidates": self.candidates,
            "cards_accepted": self.cards_accepted,
            "cards_rejected": self.cards_rejected,
            "cards_needing_review": self.cards_needing_review,
            "acceptance_rate": self.acceptance_rate,
            "unsupported_card_rate": self.unsupported_card_rate,
            "uncited_card_rate": self.uncited_card_rate,
            "duplicate_rate": self.duplicate_rate,
            "mean_cards_per_topic": self.mean_cards_per_topic,
            "type_distribution": dict(self.type_distribution),
            "rejection_reasons": dict(self.rejection_reasons),
            "blocked_statuses": dict(self.blocked_statuses),
        }


def _answer_is_supported(card: Flashcard, evidence: TopicEvidence) -> bool:
    """Whether the cited material actually says what the card's answer says.

    Compared against the chunks the card cites, not the whole retrieval set: a
    card citing page 5 while drawing its answer from page 12 is exactly the
    failure this metric exists to catch.
    """
    if card.provenance_type is not ContentProvenance.COURSE_SOURCE:
        return True
    cited = {ref.chunk_uuid for ref in card.source_refs}
    corpus = " ".join(
        result.text for result in evidence.results if result.chunk_uuid in cited
    )
    if not corpus:
        return False

    answer_keys = stems(card.answer)
    if not answer_keys:
        return False
    # A true/false card's answer is one word; its claim lives in the
    # explanation, which is where the support has to be.
    if card.answer.strip(" .").lower() in {"true", "false"}:
        answer_keys = stems(card.explanation) or answer_keys
    return len(answer_keys & stems(corpus)) / len(answer_keys) >= 0.8


def measure_generation(
    results: list[tuple[GenerationResult, TopicEvidence]],
) -> GenerationMetrics:
    """Measure one or more generation runs."""
    metrics = GenerationMetrics()

    for outcome, evidence in results:
        metrics.topics += 1
        metrics.candidates += outcome.candidates_considered
        metrics.cards_rejected += len(outcome.rejected)
        metrics.cards_per_topic.append(len(outcome.cards))

        if outcome.status is not GenerationStatus.GENERATED:
            metrics.topics_blocked += 1
            key = outcome.status.value
            metrics.blocked_statuses[key] = metrics.blocked_statuses.get(key, 0) + 1

        for rejected in outcome.rejected:
            for reason in rejected.reasons:
                metrics.rejection_reasons[reason.value] = (
                    metrics.rejection_reasons.get(reason.value, 0) + 1
                )

        for card in outcome.cards:
            metrics.cards_accepted += 1
            key = card.card_type.value
            metrics.type_distribution[key] = metrics.type_distribution.get(key, 0) + 1

            if card.validity_status is ValidationOutcome.NEEDS_REVIEW:
                metrics.cards_needing_review += 1
            if (
                card.provenance_type is ContentProvenance.COURSE_SOURCE
                and not card.source_refs
            ):
                metrics.cards_without_citation += 1
            if not _answer_is_supported(card, evidence):
                metrics.cards_unsupported += 1

    logger.info("flashcards.generation_measured", **metrics.as_dict())
    return metrics


@dataclass
class ReviewMetrics:
    """Measurements over a set of completed reviews."""

    reviews: int = 0
    again: int = 0
    hard: int = 0
    good: int = 0
    easy: int = 0
    same_session_repeats: int = 0
    delayed_successes: int = 0
    lapses: int = 0

    strength_distribution: dict[str, int] = field(default_factory=dict)
    intervals: list[float] = field(default_factory=list)
    invalid_intervals: int = 0

    @property
    def lapse_rate(self) -> float:
        if not self.reviews:
            return 0.0
        return round(self.lapses / self.reviews, 4)

    @property
    def mean_interval_days(self) -> float:
        if not self.intervals:
            return 0.0
        return round(sum(self.intervals) / len(self.intervals), 3)

    @property
    def rating_distribution(self) -> dict[str, float]:
        if not self.reviews:
            return {}
        return {
            "again": round(self.again / self.reviews, 4),
            "hard": round(self.hard / self.reviews, 4),
            "good": round(self.good / self.reviews, 4),
            "easy": round(self.easy / self.reviews, 4),
        }

    @property
    def delayed_success_rate(self) -> float:
        """Share of reviews that demonstrated anything durable.

        The number worth watching. A deck answered entirely in one sitting has
        a high pass rate and a delayed success rate near zero, and only the
        second of those describes learning.
        """
        if not self.reviews:
            return 0.0
        return round(self.delayed_successes / self.reviews, 4)

    def as_dict(self) -> dict:
        return {
            "reviews": self.reviews,
            "rating_distribution": self.rating_distribution,
            "lapse_rate": self.lapse_rate,
            "mean_interval_days": self.mean_interval_days,
            "same_session_repeats": self.same_session_repeats,
            "delayed_successes": self.delayed_successes,
            "delayed_success_rate": self.delayed_success_rate,
            "strength_distribution": dict(self.strength_distribution),
            "invalid_intervals": self.invalid_intervals,
        }


def measure_reviews(
    reviews: list[FlashcardReview],
    events: list | None = None,
    delayed_hours: float = 20.0,
) -> ReviewMetrics:
    """Measure a set of completed reviews."""
    metrics = ReviewMetrics()

    for review in reviews:
        metrics.reviews += 1
        metrics.intervals.append(review.new_interval_days)
        if review.new_interval_days <= 0:
            metrics.invalid_intervals += 1
        if review.same_session_repeat:
            metrics.same_session_repeats += 1
        elif (
            review.rating is not ReviewRating.AGAIN
            and review.elapsed_hours is not None
            and review.elapsed_hours >= delayed_hours
        ):
            metrics.delayed_successes += 1

        if review.rating is ReviewRating.AGAIN:
            metrics.again += 1
            metrics.lapses += 1
        elif review.rating is ReviewRating.HARD:
            metrics.hard += 1
        elif review.rating is ReviewRating.GOOD:
            metrics.good += 1
        else:
            metrics.easy += 1

    for event in events or []:
        key = event.strength.value
        metrics.strength_distribution[key] = (
            metrics.strength_distribution.get(key, 0) + 1
        )

    logger.info("flashcards.reviews_measured", **metrics.as_dict())
    return metrics


def measure_queue(queue: ReviewQueue) -> dict:
    """What one queue looked like.

    `overdue_share` is the one to watch over time: a steadily rising value
    means the student is being given more than they can finish, which is a
    planning problem rather than a scheduling one.
    """
    count = queue.card_count or 1
    return {
        "cards": queue.card_count,
        "new_cards": queue.new_card_count,
        "due_cards": queue.due_card_count,
        "overdue_cards": queue.overdue_card_count,
        "overdue_share": round(queue.overdue_card_count / count, 4),
        "deferred": queue.deferred_count,
        "estimated_minutes": queue.estimated_minutes,
        "available_minutes": queue.available_minutes,
        "topics": len(queue.topic_distribution),
        "courses": len(queue.course_distribution),
        "fits_budget": (
            queue.available_minutes is None
            or queue.estimated_minutes <= queue.available_minutes
        ),
    }


def measure_card_health(
    cards: list[Flashcard], states: list[FlashcardReviewState] | None = None
) -> dict:
    """The state of a student's deck.

    `stale_share` is the number that says whether the lifecycle is working. It
    should rise when material is deleted and fall when it is replaced; a value
    that only ever rises means revalidation is not being called.
    """
    total = len(cards) or 1
    by_status: dict[str, int] = {}
    for card in cards:
        by_status[card.status.value] = by_status.get(card.status.value, 0) + 1

    suspended = sum(1 for state in (states or []) if state.suspended)
    return {
        "cards": len(cards),
        "by_status": by_status,
        "active_share": round(
            by_status.get(CardStatus.ACTIVE.value, 0) / total, 4
        ),
        "stale_share": round(by_status.get(CardStatus.STALE.value, 0) / total, 4),
        "needs_review_share": round(
            by_status.get(CardStatus.NEEDS_REVIEW.value, 0) / total, 4
        ),
        "student_created": sum(
            1 for c in cards if c.origin.value == "student_created"
        ),
        "student_edited": sum(1 for c in cards if c.student_edited),
        "suspended": suspended,
    }


def aggregate(runs: list[GenerationMetrics]) -> dict:
    """Roll several generation runs into the numbers worth watching.

    The grounding rate is reported as a maximum as well as a mean, because a
    mean hides the one topic that invented something and that topic is the
    whole problem.
    """
    if not runs:
        return {}
    return {
        "runs": len(runs),
        "topics": sum(r.topics for r in runs),
        "cards_accepted": sum(r.cards_accepted for r in runs),
        "mean_unsupported_card_rate": round(
            sum(r.unsupported_card_rate for r in runs) / len(runs), 4
        ),
        "worst_unsupported_card_rate": max(r.unsupported_card_rate for r in runs),
        "mean_uncited_card_rate": round(
            sum(r.uncited_card_rate for r in runs) / len(runs), 4
        ),
        "worst_uncited_card_rate": max(r.uncited_card_rate for r in runs),
        "mean_blocked_rate": round(
            sum(r.blocked_rate for r in runs) / len(runs), 4
        ),
        "mean_cards_per_topic": round(
            sum(r.mean_cards_per_topic for r in runs) / len(runs), 2
        ),
    }


def evidence_is_never_strong(events: list) -> bool:
    """Whether the flashcard evidence cap held.

    Checked as a metric as well as a test, because the cap is the product rule
    this phase turns on and a regression in it would otherwise be invisible
    until Phase 8 started concluding things.
    """
    return all(event.strength is not EvidenceStrength.STRONG for event in events)
