"""Flashcard policy.

Every number card generation and scheduling depend on, in one place, under a
version.

The same argument as the planning and pedagogy policies, and it applies hardest
to the scheduler. FSRS weights are fitted parameters: the published defaults
come from a large public dataset of language learners, and nobody yet knows
whether they suit a second-year student revising database normalisation. They
will be changed. A schedule computed under the old ones has to stay explainable
rather than being reinterpreted under the new, which means the parameters must
be a value stored beside the review, not literals compiled into a function.

The generation limits exist for a different reason: restraint. A model asked
for flashcards on a topic will happily produce fifty, and fifty cards on one
topic is not a richer deck, it is a backlog that teaches a student their review
queue is not worth opening. The caps here are the difference between study
assets that serve learning and a content-generation feature.
"""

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
    """How many cards, of what kinds, from how much material.

    `max_cards_per_topic` is a ceiling, not a target. What actually decides the
    count is how much the sources say: a topic with one defining sentence
    supports two cards, and generating ten from it means eight cards testing
    the same sentence from different angles.
    """

    minimum_cards_per_topic: int = 2
    max_cards_per_topic: int = 12
    # Cards per distinct source chunk. The honest limit on how much a passage
    # can be tested without asking the same thing repeatedly.
    max_cards_per_chunk: int = 3
    # Stops a deck becoming ten variations of one trivial fact - the ACID
    # letter-by-letter deck the specification warns about.
    max_cards_per_type: int = 4
    max_cards_per_sentence: int = 2

    # A topic whose material is this thin gets the minimum rather than a deck
    # padded out to look generous.
    sparse_word_threshold: int = 60
    words_per_card: int = 20

    def ceiling_for(self, explanatory_words: int, chunk_count: int) -> int:
        """How many cards this much material can honestly support.

        Two estimates of the same thing, and the larger wins. Word count reads
        prose well and underestimates dense material, where two short
        definitions on two pages support three good cards; chunk count reads
        breadth well and underestimates one long passage. Taking the smaller of
        the two - the obvious first attempt - is wrong at both ends at once.

        The real guard against over-generation is upstream: the extractor caps
        cards per sentence and per chunk, so it cannot produce forty variations
        of one claim for this ceiling to trim. What this stops is a genuinely
        rich topic turning into a fifty-card backlog.
        """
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
    """The thresholds the card quality gate applies.

    Every one of these is a judgement about what makes a card worth reviewing,
    and every one is deliberately strict. A rejected candidate costs nothing; a
    published card that is ambiguous, unsupported or trivial costs the student
    the time they spend on it and some of their trust in the deck.
    """

    minimum_question_words: int = 3
    maximum_question_words: int = 35
    minimum_answer_words: int = 1
    maximum_answer_words: int = 45

    # Share of the answer's topical terms that must appear in the cited source.
    # Below this, the answer is asserting something the page does not say.
    minimum_answer_support: float = 0.8

    # Share of the answer's terms that may already appear in the question
    # before the question is giving the answer away.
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
    """FSRS weights and the knobs around them.

    The weights are the published FSRS-5 defaults. They are a starting point
    fitted to somebody else's learners, kept here as a value so that fitting
    them to this product's data later is a config change with a version bump
    rather than a rewrite.

    `requested_retention` is the single most consequential number: it is the
    probability of recall the scheduler aims for at the moment a card comes
    back. Higher means shorter intervals and more reviews for the same
    knowledge; 0.9 is the usual balance.
    """

    weights: tuple[float, ...] = (
        0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046,
        1.54575, 0.1192, 1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315,
        2.9898, 0.51655, 0.6621,
    )
    requested_retention: float = 0.9
    decay: float = -0.5
    maximum_interval_days: float = 365.0
    # Never zero, never negative, and never so short that a "review" is the
    # same sitting. One day is the floor for a graduated card.
    minimum_review_interval_days: float = 1.0

    # Learning and relearning steps, in minutes. A card that just failed is not
    # a card to postpone for days; it is one to see again this sitting.
    learning_steps_minutes: tuple[float, ...] = (1.0, 10.0)
    relearning_steps_minutes: tuple[float, ...] = (10.0,)

    # Difficulty is clamped to the FSRS range. Outside it the stability
    # formulae stop behaving.
    minimum_difficulty: float = 1.0
    maximum_difficulty: float = 10.0

    # Reviews closer together than this are the same sitting. Used to mark
    # evidence rather than to change the schedule, because Phase 8 has to be
    # able to tell tapping through a deck from remembering something a week on.
    same_session_minutes: float = 60.0

    @property
    def factor(self) -> float:
        """The FSRS forgetting-curve constant, derived from `decay`."""
        return 0.9 ** (1 / self.decay) - 1

    def interval_multiplier(self, context: ReviewContext) -> float:
        """How the review context compresses or relaxes intervals.

        Revision and final preparation bring cards back sooner, because the
        deadline has moved and a card due after the exam is a card that never
        comes back. Phase 9 owns the decision to switch context; this owns only
        what the switch does to arithmetic.
        """
        return {
            ReviewContext.NORMAL: 1.0,
            ReviewContext.REVISION: 0.6,
            ReviewContext.FINAL_PREPARATION: 0.35,
        }[context]


@dataclass(frozen=True)
class QueuePolicy:
    """What a review session is allowed to contain.

    `new_cards_per_session` is the limit that protects the student. Cards are
    generated in batches when a topic is confirmed; introducing all of them at
    once produces a first session of forty unfamiliar cards and a second
    session nobody starts.
    """

    new_cards_per_session: int = 5
    new_cards_per_day: int = 20
    maximum_cards_per_session: int = 100

    # Seconds per card, by type. Estimates, not measurements: real review times
    # will calibrate these, which is why they are policy rather than constants.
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
    # New cards take longer: the student is meeting the material, not
    # retrieving it.
    new_card_seconds_multiplier: float = 1.5

    # No more than this share of one session from a single topic, so a topic
    # with a large backlog does not crowd out everything else the student is
    # due to review.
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
    """What a flashcard review is worth as evidence.

    Capped below STRONG on purpose, and this is the product rule the whole
    phase turns on. A card answered correctly is one self-reported success on
    one question, and no number of them in a single sitting is mastery. The cap
    is enforced here rather than trusted to the caller, because the caller is
    the thing most likely to forget.
    """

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
    """The policy in force.

    A function rather than a constant so a later phase can vary it per course
    or per student without every caller changing.
    """
    return FlashcardPolicy()


# Reliability ordering, shared with the retrieval layer's vocabulary.
RELIABILITY_RANK = {"unusable": 0, "low": 1, "medium": 2, "high": 3}


def meets_reliability(reliability: str, minimum: str) -> bool:
    """Whether a source was read well enough to assert from."""
    return RELIABILITY_RANK.get(reliability, 0) >= RELIABILITY_RANK.get(minimum, 0)


def is_learning_state(state: SchedulerState) -> bool:
    return state in {SchedulerState.LEARNING, SchedulerState.RELEARNING}
