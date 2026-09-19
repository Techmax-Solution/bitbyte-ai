"""Flashcard policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from app.flashcards.schemas import (
    CardType,
    ReviewContext,
    SchedulerState,
)


@dataclass(frozen=True)
class GenerationPolicy:
    """How many cards, of what kinds, from how much material."""

    minimum_cards_per_topic: int = 2
    max_cards_per_topic: int = 12
    # The honest limit on how much one passage can be tested.
    max_cards_per_chunk: int = 3
    # Stops the ACID letter-by-letter deck the specification warns about.
    max_cards_per_type: int = 4
    max_cards_per_sentence: int = 2

    # Thin material gets the minimum rather than a deck padded to look generous.
    sparse_word_threshold: int = 60
    words_per_card: int = 20

    def ceiling_for(self, explanatory_words: int, chunk_count: int) -> int:
        """How many cards this much material can honestly support."""
        if explanatory_words < self.sparse_word_threshold:
            return self.minimum_cards_per_topic
        by_chunks = max(1, chunk_count) * self.max_cards_per_chunk
        by_words = explanatory_words // self.words_per_card
        return max(
            self.minimum_cards_per_topic,
            min(self.max_cards_per_topic, max(by_chunks, by_words)),
        )


@dataclass(frozen=True)
class QualityPolicy:
    """The thresholds the card quality gate applies."""

    minimum_question_words: int = 3
    maximum_question_words: int = 35
    minimum_answer_words: int = 1
    maximum_answer_words: int = 45

    # Below this, the answer asserts something the page does not say.
    minimum_answer_support: float = 0.8

    # Above this, the question is giving the answer away.
    maximum_answer_leakage: float = 0.6

    # Two questions this similar are asking the same thing.
    duplicate_question_similarity: float = 0.8
    # Or: similar questions with near-identical answers.
    near_duplicate_question_similarity: float = 0.5
    duplicate_answer_similarity: float = 0.8

    # Below this reliability, the source was read too badly to assert from.
    minimum_source_reliability: str = "medium"

    # A question asking this many separate things is several cards.
    maximum_question_clauses: int = 2


@dataclass(frozen=True)
class SchedulerParameters:
    """FSRS weights and the knobs around them."""

    weights: tuple[float, ...] = (
        0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046,
        1.54575, 0.1192, 1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315,
        2.9898, 0.51655, 0.6621,
    )
    requested_retention: float = 0.9
    decay: float = -0.5
    maximum_interval_days: float = 365.0
    # One day is the floor: below it a "review" is the same sitting.
    minimum_review_interval_days: float = 1.0

    # Minutes. A card that just failed is one to see again this sitting.
    learning_steps_minutes: tuple[float, ...] = (1.0, 10.0)
    relearning_steps_minutes: tuple[float, ...] = (10.0,)

    # Outside the FSRS range the stability formulae stop behaving.
    minimum_difficulty: float = 1.0
    maximum_difficulty: float = 10.0

    # Marks evidence, not the schedule: Phase 8 must tell tapping from remembering.
    same_session_minutes: float = 60.0

    @property
    def factor(self) -> float:
        """The FSRS forgetting-curve constant, derived from `decay`."""
        return 0.9 ** (1 / self.decay) - 1

    def interval_multiplier(self, context: ReviewContext) -> float:
        """How the review context compresses or relaxes intervals."""
        return {
            ReviewContext.NORMAL: 1.0,
            ReviewContext.REVISION: 0.6,
            ReviewContext.FINAL_PREPARATION: 0.35,
        }[context]


@dataclass(frozen=True)
class QueuePolicy:
    """What a review session is allowed to contain."""

    new_cards_per_session: int = 5
    new_cards_per_day: int = 20
    maximum_cards_per_session: int = 100

    # Estimates, not measurements, which is why they are policy not constants.
    seconds_per_card: dict[str, int] = field(
        default_factory=lambda: {
            CardType.FACTUAL.value: 20,
            CardType.CONCEPTUAL.value: 35,
            CardType.PROCEDURAL.value: 35,
            CardType.APPLICATION.value: 50,
            CardType.MISCONCEPTION.value: 25,
            CardType.COMPARISON.value: 40,
        }
    )
    default_seconds_per_card: int = 30
    # New cards take longer: meeting the material, not retrieving it.
    new_card_seconds_multiplier: float = 1.5

    # So a topic with a large backlog does not crowd out everything else.
    maximum_topic_share: float = 0.6

    def seconds_for(self, card_type: CardType, is_new: bool = False) -> int:
        base = self.seconds_per_card.get(
            card_type.value, self.default_seconds_per_card
        )
        if is_new:
            return int(round(base * self.new_card_seconds_multiplier))
        return base


@dataclass(frozen=True)
class EvidencePolicy:
    """What a flashcard review is worth as evidence."""

    # Hours after which a successful recall is durable rather than recent.
    delayed_retrieval_hours: float = 20.0
    # Reviews of the same card within this window are the same sitting.
    same_session_hours: float = 1.0


@dataclass(frozen=True)
class FlashcardPolicy:
    """Everything Phase 6 decides by, as one versioned value."""

    version: str = "1.0.0"
    generation: GenerationPolicy = field(default_factory=GenerationPolicy)
    quality: QualityPolicy = field(default_factory=QualityPolicy)
    scheduler: SchedulerParameters = field(default_factory=SchedulerParameters)
    queue: QueuePolicy = field(default_factory=QueuePolicy)
    evidence: EvidencePolicy = field(default_factory=EvidencePolicy)


@lru_cache
def get_policy() -> FlashcardPolicy:
    """The policy in force."""
    return FlashcardPolicy()


# Reliability ordering, shared with the retrieval layer's vocabulary.
RELIABILITY_RANK = {"unusable": 0, "low": 1, "medium": 2, "high": 3}


def meets_reliability(reliability: str, minimum: str) -> bool:
    """Whether a source was read well enough to assert from."""
    return RELIABILITY_RANK.get(reliability, 0) >= RELIABILITY_RANK.get(minimum, 0)


def is_learning_state(state: SchedulerState) -> bool:
    return state in {SchedulerState.LEARNING, SchedulerState.RELEARNING}
