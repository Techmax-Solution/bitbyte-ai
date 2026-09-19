"""Flashcard and study-asset contracts.

What Laravel sends to generate or review study assets, and what comes back.

Three separations run through this module and none of them may collapse.

**Card versus schedule.** A `Flashcard` is a question with an answer and the
evidence behind it. A `FlashcardReviewState` is when that card should next come
back for one student. They are different objects with different lifetimes: a
card can be regenerated, invalidated by a deleted source or edited by its owner
without touching the schedule, and a schedule advances every few days without
the card changing a word. Merging them is how a card edit silently resets
somebody's six-week interval.

**Schedule versus mastery.** A card's stability is a claim about when it will
be forgotten. It is not a claim about whether the student understands the
topic, and nothing here computes one. Phase 6 emits retrieval evidence; Phase 8
decides what it means. A student pressing Easy once has told us something worth
recording and almost nothing worth concluding.

**Proposal versus record.** Laravel owns the cards, the reviews and the due
state. This service proposes cards, validates them, and computes what the next
interval should be. `FlashcardReviewState` travels in the request and comes back
in the response, the same way the planning snapshot and the session state do -
one copy of a student's progress, held by the system of record.

The evidence event type is deliberately the one Phase 5 already defined rather
than a second one. Phase 8 should consume a single stream.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from app.retrieval.answering import SourceScope
from app.tutor.schemas import (
    ContentProvenance,
    LessonCitation,
)

# The structured citation, shared with Phase 5 rather than redefined. A card
# carries the chunk and source-unit identifiers, not merely a printable string,
# because "Lecture 5.pdf - page 7" cannot be re-checked against anything when
# the file is reprocessed.
SourceCitation = LessonCitation

# Bumped when card generation changes in a way that alters what is produced, so
# a card stays explainable under the rules that made it.
GENERATION_VERSION = "1.0.0"

# Bumped when asset generation changes shape or content.
ASSET_VERSION = "1.0.0"

# Algorithm plus parameter set. Stored on every review so a schedule computed
# last term stays explainable after an upgrade, and so a future scheduler can
# migrate state deliberately rather than by discarding history.
SCHEDULER_VERSION = "fsrs-v1.0.0"


# --- vocabulary -------------------------------------------------------------------


class CardType(str, Enum):
    """What kind of retrieval a card asks for.

    Types are not decoration. A deck of nothing but FACTUAL recall teaches a
    student to recognise vocabulary and leaves them unable to apply it, which
    is the commonest way flashcards fail people. Only types the source material
    can actually support are generated.
    """

    FACTUAL = "factual"
    CONCEPTUAL = "conceptual"
    PROCEDURAL = "procedural"
    APPLICATION = "application"
    MISCONCEPTION = "misconception"
    COMPARISON = "comparison"


class CardStatus(str, Enum):
    """Where a card stands.

    STALE is the one that matters. A card whose supporting source was deleted
    has not become wrong, but it has stopped being course-grounded, and
    continuing to show it as though the lecturer still backed it is the quiet
    failure this status exists to prevent. Stale cards leave the review queue
    until they are revalidated.
    """

    DRAFT = "draft"
    ACTIVE = "active"
    NEEDS_REVIEW = "needs_review"
    INVALID = "invalid"
    STALE = "stale"
    ARCHIVED = "archived"
    DELETED = "deleted"


class CardOrigin(str, Enum):
    """Who wrote the card.

    Three values rather than two, because the third is where the product
    usually gets this wrong. A card the AI wrote and the student then fixed is
    neither purely generated nor purely personal: regeneration must not
    overwrite it, and its evidence is not the same as a validated
    source-grounded card's.
    """

    AI_GENERATED = "ai_generated"
    STUDENT_CREATED = "student_created"
    AI_GENERATED_STUDENT_EDITED = "ai_generated_student_edited"


class CardDifficulty(str, Enum):
    """How much retrieval effort a card demands.

    A property of the card, never of the student. "Hard" means the question
    asks for application rather than recognition; it does not mean the person
    answering it struggles.
    """

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ValidationOutcome(str, Enum):
    """What the quality gate decided.

    NEEDS_REVIEW is not a soft rejection. It is the honest state for a card
    whose evidence is real but uncertain - a low-confidence scan, two sources
    that disagree - where publishing it silently would assert more than the
    material supports and discarding it would lose something worth keeping.
    """

    VALID = "valid"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


class RejectionReason(str, Enum):
    """Why a candidate did not become a card.

    Stable codes so the evaluation harness can report which gate is doing the
    work, and so a sudden shift in the mix is visible as a number rather than
    as a student noticing the deck got worse.
    """

    UNSUPPORTED_ANSWER = "unsupported_answer"
    AMBIGUOUS_QUESTION = "ambiguous_question"
    ANSWER_LEAKAGE = "answer_leakage"
    DUPLICATE = "duplicate"
    LOW_SOURCE_CONFIDENCE = "low_source_confidence"
    SOURCE_CONFLICT = "source_conflict"
    TOO_BROAD = "too_broad"
    TOO_TRIVIAL = "too_trivial"
    INVALID_CITATION = "invalid_citation"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ANSWER_INCONSISTENT = "answer_inconsistent"
    UNANSWERABLE = "unanswerable"


class GenerationStatus(str, Enum):
    """Whether cards could be made at all.

    Every value except GENERATED is a successful response describing a real
    state of somebody's course. Generating the cards anyway from a model's
    general knowledge of the subject is the failure that Phases 1 to 3 exist to
    prevent, and it would land here.
    """

    GENERATED = "generated"
    INSUFFICIENT_INSTRUCTIONAL_EVIDENCE = "insufficient_instructional_evidence"
    MISSING_SOURCE_COVERAGE = "missing_source_coverage"
    BLOCKED_LOW_CONFIDENCE = "blocked_low_confidence"
    BLOCKED_SOURCE_CONFLICT = "blocked_source_conflict"
    NO_TESTABLE_CONCEPTS = "no_testable_concepts"


class ReviewRating(int, Enum):
    """The student's own report of how recall went.

    Ordered so the scheduler can compare them, and integer-valued because the
    algorithm arithmetic uses the grade directly.

    These are self-reported. A student pressing Easy has told us the card felt
    easy, which is useful for scheduling and weak as evidence about what they
    know - the two uses must not be confused.
    """

    AGAIN = 1
    HARD = 2
    GOOD = 3
    EASY = 4

    @property
    def is_lapse(self) -> bool:
        return self is ReviewRating.AGAIN

    @property
    def label(self) -> str:
        return self.name.lower()


class SchedulerState(str, Enum):
    """Where a card sits in the scheduler's own lifecycle.

    LEARNING and RELEARNING are measured in minutes and exist because a card
    just failed is not a card to postpone for days. REVIEW is the long-interval
    state the whole system is aiming at.
    """

    NEW = "new"
    LEARNING = "learning"
    REVIEW = "review"
    RELEARNING = "relearning"


class DueStatus(str, Enum):
    """Whether a card wants reviewing now.

    OVERDUE is kept distinct from DUE because it changes ordering: a card three
    weeks past its date has been forgotten further than one due this morning,
    and showing them in date order would leave the worst-decayed cards last.
    """

    NEW = "new"
    LEARNING = "learning"
    DUE = "due"
    OVERDUE = "overdue"
    NOT_DUE = "not_due"
    SUSPENDED = "suspended"


class ReviewContext(str, Enum):
    """What the review is for.

    NORMAL is spaced retrieval across a semester. REVISION and
    FINAL_PREPARATION compress intervals as an exam approaches, and are
    accepted here as a scheduler input so that Phase 9 can drive them without a
    second scheduler being written. Phase 6 implements the input, not the
    revision logic.
    """

    NORMAL = "normal"
    REVISION = "revision"
    FINAL_PREPARATION = "final_preparation"


class AssetType(str, Enum):
    """A persistent study asset other than a card."""

    CONCEPT_BRIEF = "concept_brief"
    LAYERED_EXPLANATION = "layered_explanation"
    WORKED_EXAMPLE = "worked_example"
    TOPIC_SUMMARY = "topic_summary"
    REVISION_NOTE = "revision_note"


class ExplanationLevel(str, Enum):
    """How much detail an explanation goes into.

    Every level is held to the same accuracy. "Simple" means fewer words, not
    fewer qualifiers: reducing "1NF ensures each attribute contains atomic
    values" to "1NF means making tables simple" is not a simpler explanation,
    it is a wrong one that reads more easily.
    """

    SIMPLE = "simple"
    STANDARD = "standard"
    DEEP = "deep"


class GenerationTrigger(str, Enum):
    """Why generation was asked for.

    Recorded so the cost of generation can be attributed to a cause. Cards
    regenerated on every page view is the failure mode this makes visible.
    """

    MAP_CONFIRMED = "map_confirmed"
    LESSON_COMPLETED = "lesson_completed"
    STUDENT_REQUESTED = "student_requested"
    REVIEW_ACTIVITY_REQUIRES_CARDS = "review_activity_requires_cards"
    REVISION_MODE = "revision_mode"
    NEW_SOURCE_MATERIAL = "new_source_material"


class RevalidationOutcome(str, Enum):
    """What happened to an existing card when its sources were re-checked."""

    STILL_VALID = "still_valid"
    SOURCES_UPDATED = "sources_updated"
    COVERAGE_IMPROVED = "coverage_improved"
    ANSWER_CHANGED = "answer_changed"
    STALE_UNSUPPORTED = "stale_unsupported"
    NEEDS_REVIEW = "needs_review"
    PROTECTED_STUDENT_EDIT = "protected_student_edit"


# --- cards ------------------------------------------------------------------------


class Flashcard(BaseModel):
    """One card, with the evidence behind it.

    Not canonical. Laravel owns the card record, its visibility and its
    deletion; this is what the service proposes or revalidates.

    `source_refs` carries structured citations rather than a printable string,
    because the whole lifecycle depends on being able to ask "is this chunk
    still indexed?" when a file is deleted or reprocessed.
    """

    uuid: UUID = Field(default_factory=uuid4)
    student_uuid: UUID | None = None
    course_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    topic_title: str = ""

    card_type: CardType = CardType.FACTUAL
    question: str
    answer: str
    explanation: str = ""

    difficulty: CardDifficulty = CardDifficulty.MEDIUM
    provenance_type: ContentProvenance = ContentProvenance.COURSE_SOURCE
    source_refs: list[SourceCitation] = Field(default_factory=list)

    origin: CardOrigin = CardOrigin.AI_GENERATED
    student_edited: bool = False
    status: CardStatus = CardStatus.ACTIVE
    validity_status: ValidationOutcome = ValidationOutcome.VALID

    # The sentence this card was read out of, kept so a regeneration can tell
    # whether the material behind the card actually changed.
    source_sentence: str = ""
    # Stable identity across regenerations: the same concept read from the same
    # place produces the same key, which is what lets a student's edit survive.
    origin_key: str = ""

    card_version: int = 1
    generation_version: str = GENERATION_VERSION
    model_version: str = ""
    prompt_version: str = ""
    source_snapshot: str = ""

    created_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def is_course_grounded(self) -> bool:
        """Whether this card may be presented as backed by the course.

        Requires both a course-source label and actual citations. Either alone
        is how supplementary or personal content ends up wearing the lecturer's
        authority.
        """
        return (
            self.provenance_type is ContentProvenance.COURSE_SOURCE
            and bool(self.source_refs)
            and self.origin is not CardOrigin.STUDENT_CREATED
        )

    @property
    def is_reviewable(self) -> bool:
        """Whether this card belongs in a normal review queue."""
        return self.status is CardStatus.ACTIVE


class FlashcardCandidate(BaseModel):
    """A card before the quality gate has seen it.

    Kept as a distinct type so that raw generation output cannot be mistaken
    for a publishable card anywhere in the pipeline. Nothing becomes a
    `Flashcard` without passing through validation.
    """

    question: str
    answer: str
    explanation: str = ""
    card_type: CardType = CardType.FACTUAL
    difficulty: CardDifficulty = CardDifficulty.MEDIUM
    provenance_type: ContentProvenance = ContentProvenance.COURSE_SOURCE
    source_refs: list[SourceCitation] = Field(default_factory=list)
    source_sentence: str = ""
    origin_key: str = ""
    # Which chunk the answer was read out of, so the source-support gate checks
    # against the right text rather than the whole retrieval set.
    source_chunk_uuid: UUID | None = None


class FlashcardValidation(BaseModel):
    """The quality gate's verdict on one candidate."""

    outcome: ValidationOutcome
    reasons: list[RejectionReason] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    duplicate_of_uuid: UUID | None = None
    similarity: float = 0.0

    @property
    def is_publishable(self) -> bool:
        return self.outcome in {ValidationOutcome.VALID, ValidationOutcome.NEEDS_REVIEW}


class RejectedCandidate(BaseModel):
    """A candidate that did not make it, and why.

    Returned rather than dropped. A generation run that produced two cards from
    nine candidates is telling the operator something about the material, and
    silently reporting "2 cards" hides it.
    """

    question: str
    card_type: CardType
    reasons: list[RejectionReason] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# --- generation -------------------------------------------------------------------


class TopicCardRequest(BaseModel):
    """Ask for cards on one confirmed topic.

    The topic arrives from Laravel rather than being looked up, for the same
    reason the planning snapshot and the tutor's topic context do: the
    confirmed map is Laravel's, and cards built from the service's own idea of
    the topic would ignore the student's edits to it.
    """

    student_uuid: UUID | None = None
    course_uuid: UUID
    course_title: str = ""
    topic_uuid: UUID | None = None
    topic_title: str
    course_map_version: int = 0

    coverage_status: str = ""
    scope_status: str = ""
    important_concepts: list[str] = Field(default_factory=list)
    learning_objectives: list[str] = Field(default_factory=list)
    sibling_topic_titles: list[str] = Field(default_factory=list)

    source_scope: SourceScope = SourceScope.COURSE_MATERIALS_ONLY
    allow_supplementary: bool = False
    trigger: GenerationTrigger = GenerationTrigger.STUDENT_REQUESTED

    # Cards Laravel already holds for this topic, so the duplicate gate can see
    # them and a regeneration does not propose what already exists.
    existing_cards: list[Flashcard] = Field(default_factory=list)
    max_cards: int | None = None
    correlation_id: str | None = None


class GenerationResult(BaseModel):
    """What one generation run produced.

    A run that produced nothing is a normal outcome with a status explaining
    which kind of nothing it was, not an error.
    """

    status: GenerationStatus
    topic_uuid: UUID | None = None
    topic_title: str = ""
    cards: list[Flashcard] = Field(default_factory=list)
    rejected: list[RejectedCandidate] = Field(default_factory=list)

    message: str = ""
    reason_code: str = ""
    support_status: str = ""
    topic_in_scope: bool = False
    candidates_considered: int = 0

    source_snapshot: str = ""
    retrieval_trace_id: str = ""
    generation_version: str = GENERATION_VERSION
    warnings: list[str] = Field(default_factory=list)

    @property
    def generated_any(self) -> bool:
        return bool(self.cards)

    @property
    def type_distribution(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for card in self.cards:
            counts[card.card_type.value] = counts.get(card.card_type.value, 0) + 1
        return counts


# --- scheduling -------------------------------------------------------------------


class FlashcardReviewState(BaseModel):
    """When one card should next come back, for one student.

    Carries the scheduler's own working state - stability and difficulty - so
    that a schedule can be recomputed and explained rather than only obeyed.
    Both are properties of a card-student pair, not of the student.

    `applied_review_uuids` is what makes review submission idempotent without
    the service keeping a database: a retried request naming a review already
    applied returns the state untouched.
    """

    card_uuid: UUID
    student_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    course_uuid: UUID | None = None

    scheduler_version: str = SCHEDULER_VERSION
    state: SchedulerState = SchedulerState.NEW
    due_at: datetime | None = None
    last_reviewed_at: datetime | None = None

    review_count: int = 0
    lapse_count: int = 0
    # Days. Fractional below a day so learning steps can be minutes without a
    # second unit, and so an interval is never silently rounded to zero.
    current_interval_days: float = 0.0
    # FSRS state. Stability is the number of days until recall probability
    # falls to the target; difficulty is 1-10 and describes the card.
    stability: float = 0.0
    difficulty: float = 0.0
    learning_step: int = 0

    suspended: bool = False
    # Recent review identifiers, newest last. Bounded: this is a replay guard,
    # not an audit log, and the audit log is Laravel's.
    applied_review_uuids: list[UUID] = Field(default_factory=list)

    @property
    def is_new(self) -> bool:
        return self.state is SchedulerState.NEW or self.review_count == 0


class ReviewSubmission(BaseModel):
    """One rating, submitted once.

    `review_uuid` is generated by the client and is the idempotency key. A
    dropped connection that causes the same rating to arrive twice must not
    advance the schedule twice, and the only thing that can tell the difference
    between a retry and a genuine second review is an identifier the caller
    chose before sending.
    """

    review_uuid: UUID = Field(default_factory=uuid4)
    review_session_uuid: UUID | None = None
    card_uuid: UUID
    rating: ReviewRating
    reviewed_at: datetime
    # Set when the product captured an actual typed answer, so a self-rating
    # can be read alongside whether the answer was right.
    response_correct: bool | None = None
    hint_used: bool = False
    duration_ms: int | None = None
    context: ReviewContext = ReviewContext.NORMAL


class FlashcardReview(BaseModel):
    """One completed review, as history.

    Append-only by contract: every field describes what was true at the moment
    of the review, so a schedule can be reconstructed rather than trusted. The
    before-and-after intervals are both kept because "this card jumped from six
    days to a month" is the question people actually ask.
    """

    uuid: UUID = Field(default_factory=uuid4)
    review_session_uuid: UUID | None = None
    card_uuid: UUID
    student_uuid: UUID | None = None
    topic_uuid: UUID | None = None

    reviewed_at: datetime
    rating: ReviewRating

    previous_due_at: datetime | None = None
    new_due_at: datetime | None = None
    previous_interval_days: float = 0.0
    new_interval_days: float = 0.0
    previous_state: SchedulerState = SchedulerState.NEW
    new_state: SchedulerState = SchedulerState.LEARNING

    # Hours since the previous review of this card. The single most useful
    # number for telling durable retrieval from tapping through a deck.
    elapsed_hours: float | None = None
    same_session_repeat: bool = False

    response_correct: bool | None = None
    hint_used: bool = False
    duration_ms: int | None = None

    scheduler_version: str = SCHEDULER_VERSION
    context: ReviewContext = ReviewContext.NORMAL
    validity: str = "valid"


class ScheduleDecision(BaseModel):
    """What the scheduler worked out, before anything is persisted."""

    state: FlashcardReviewState
    review: FlashcardReview
    interval_days: float
    due_at: datetime
    scheduler_version: str = SCHEDULER_VERSION


# --- queue and sessions -----------------------------------------------------------


class QueuedCard(BaseModel):
    """One card in a review queue, with why it is there."""

    card: Flashcard
    state: FlashcardReviewState
    due_status: DueStatus
    # How far past its due date, in days. Zero for new cards and cards due now.
    overdue_days: float = 0.0
    priority: float = 0.0
    estimated_seconds: int = 30
    reason_codes: list[str] = Field(default_factory=list)


class ReviewQueueRequest(BaseModel):
    """Ask for a set of cards to review.

    `available_minutes` is the constraint that matters. Phase 4 allocated ten
    minutes; returning eighty cards is not a fuller queue, it is a queue nobody
    finishes, and it makes the plan untrustworthy.
    """

    student_uuid: UUID
    timezone: str = "UTC"
    now: datetime | None = None

    course_uuids: list[UUID] = Field(default_factory=list)
    topic_uuids: list[UUID] = Field(default_factory=list)

    cards: list[Flashcard] = Field(default_factory=list)
    states: list[FlashcardReviewState] = Field(default_factory=list)

    available_minutes: int | None = None
    max_cards: int | None = None
    max_new_cards: int | None = None
    context: ReviewContext = ReviewContext.NORMAL
    # Set by Laravel when the mission activity this fulfils is known, so the
    # queue can be traced back to the plan that asked for it.
    mission_activity_uuid: UUID | None = None
    correlation_id: str | None = None


class ReviewQueue(BaseModel):
    """An ordered, feasible set of cards to review now."""

    uuid: UUID = Field(default_factory=uuid4)
    student_uuid: UUID
    cards: list[QueuedCard] = Field(default_factory=list)

    estimated_minutes: float = 0.0
    available_minutes: int | None = None
    new_card_count: int = 0
    due_card_count: int = 0
    overdue_card_count: int = 0

    # Cards that were due and did not fit. Reported rather than hidden: a
    # student with ninety due cards and ten minutes should be told, not left to
    # discover the backlog.
    deferred_count: int = 0
    topic_distribution: dict[str, int] = Field(default_factory=dict)
    course_distribution: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    generated_at: datetime | None = None

    @property
    def card_count(self) -> int:
        return len(self.cards)


class ReviewSessionState(BaseModel):
    """A review session in progress, held by Laravel between calls.

    Resuming is not a feature here either: the queue and what has been answered
    travel in the request, so a dropped connection loses nothing that was
    already submitted.
    """

    session_uuid: UUID = Field(default_factory=uuid4)
    student_uuid: UUID
    queue: ReviewQueue
    completed_card_uuids: list[UUID] = Field(default_factory=list)
    applied_review_uuids: list[UUID] = Field(default_factory=list)
    started_at: datetime | None = None
    context: ReviewContext = ReviewContext.NORMAL

    @property
    def remaining_card_uuids(self) -> list[UUID]:
        done = set(self.completed_card_uuids)
        return [q.card.uuid for q in self.queue.cards if q.card.uuid not in done]


class ReviewProgress(BaseModel):
    """Where the student is in the session.

    No countdown. `estimated_remaining_minutes` is information, not pressure.
    """

    card_index: int = 0
    total_cards: int = 0
    estimated_remaining_minutes: float = 0.0


class ReviewOutcome(BaseModel):
    """The result of one rating.

    `duplicate` is a successful outcome: it means the caller retried and the
    service declined to advance the schedule a second time.
    """

    state: FlashcardReviewState
    review: FlashcardReview | None = None
    evidence_events: list = Field(default_factory=list)
    duplicate: bool = False
    progress: ReviewProgress | None = None
    warnings: list[str] = Field(default_factory=list)


class ReviewSessionSummary(BaseModel):
    """How a review session went.

    Counts and next dates. No percentage, because a percentage after twenty
    cards would be read as mastery and this phase does not compute one.
    """

    session_uuid: UUID
    cards_reviewed: int = 0
    again_count: int = 0
    hard_count: int = 0
    good_count: int = 0
    easy_count: int = 0

    cards_remaining: int = 0
    completed: bool = False

    # Topics where the student pressed Again or Hard. An observation about this
    # session, not a verdict on what they know.
    weak_concepts: list[str] = Field(default_factory=list)
    next_due_earliest: datetime | None = None
    next_due_latest: datetime | None = None
    evidence_events: list = Field(default_factory=list)
    scheduler_version: str = SCHEDULER_VERSION


# --- study assets -----------------------------------------------------------------


class AssetRequest(BaseModel):
    """Ask for one study asset.

    On demand, never in bulk. Generating a brief, a summary, a revision note
    and three worked examples for every topic in a course produces a great deal
    of content nobody asked for and pays for all of it.
    """

    student_uuid: UUID | None = None
    course_uuid: UUID
    course_title: str = ""
    topic_uuid: UUID | None = None
    topic_title: str
    course_map_version: int = 0

    asset_type: AssetType
    level: ExplanationLevel = ExplanationLevel.STANDARD
    important_concepts: list[str] = Field(default_factory=list)
    learning_objectives: list[str] = Field(default_factory=list)
    sibling_topic_titles: list[str] = Field(default_factory=list)

    source_scope: SourceScope = SourceScope.COURSE_MATERIALS_ONLY
    # Inputs a revision note may prioritise from. Supplied by Laravel and by
    # later phases; Phase 6 uses them to order what it shows and computes no
    # mastery of its own from them.
    weak_topic_titles: list[str] = Field(default_factory=list)
    due_topic_titles: list[str] = Field(default_factory=list)
    misconception_codes: list[str] = Field(default_factory=list)
    assessment_note: str = ""

    # A previously generated asset. When its key still matches, it is returned
    # unchanged rather than regenerated.
    cached: StudyAsset | None = None
    correlation_id: str | None = None


class AssetSection(BaseModel):
    """One labelled part of an asset, with its own evidence."""

    heading: str
    body: str
    source_refs: list[SourceCitation] = Field(default_factory=list)
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE


class StudyAsset(BaseModel):
    """A generated study asset.

    One type with sections rather than five parallel models, because every one
    of them is "a title, some labelled prose, and the evidence behind each
    part", and five near-identical models would drift apart at the first
    change.

    `asset_key` is what makes reuse safe: same topic version, same sources,
    same generation policy means the same asset, and regenerating it would
    spend tokens to produce the same words.
    """

    uuid: UUID = Field(default_factory=uuid4)
    asset_type: AssetType
    course_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    topic_title: str = ""

    title: str = ""
    sections: list[AssetSection] = Field(default_factory=list)
    level: ExplanationLevel | None = None

    source_refs: list[SourceCitation] = Field(default_factory=list)
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    caveat: str = ""

    asset_key: str = ""
    source_snapshot: str = ""
    course_map_version: int = 0
    asset_version: str = ASSET_VERSION
    model_version: str = ""
    prompt_version: str = ""
    generated_at: datetime | None = None

    @property
    def word_count(self) -> int:
        return sum(len(section.body.split()) for section in self.sections)


class AssetResult(BaseModel):
    """An asset, or an honest account of why there is none."""

    status: GenerationStatus
    asset: StudyAsset | None = None
    reused: bool = False
    message: str = ""
    reason_code: str = ""
    retrieval_trace_id: str = ""
    warnings: list[str] = Field(default_factory=list)


# --- lifecycle --------------------------------------------------------------------


class RevalidationRequest(BaseModel):
    """Re-check existing cards against the material as it stands now.

    `active_chunk_uuids` is what Laravel still has indexed. Passing it rather
    than having the service infer deletion keeps one system of record for what
    exists.
    """

    course_uuid: UUID
    topic_uuid: UUID | None = None
    topic_title: str
    course_map_version: int = 0
    important_concepts: list[str] = Field(default_factory=list)

    cards: list[Flashcard] = Field(default_factory=list)
    # None means "do not check deletion", which is different from an empty list
    # meaning "nothing is indexed any more".
    active_chunk_uuids: list[UUID] | None = None
    topic_excluded: bool = False
    correlation_id: str | None = None


class CardRevalidation(BaseModel):
    """What happened to one card when its sources were re-checked."""

    card_uuid: UUID
    outcome: RevalidationOutcome
    status: CardStatus
    source_refs: list[SourceCitation] = Field(default_factory=list)
    removed_source_count: int = 0
    reasons: list[RejectionReason] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    # Set when regeneration would have changed a card the student has edited.
    # The proposal is offered; the student's version is never overwritten.
    superseding_candidate: FlashcardCandidate | None = None


class RevalidationResult(BaseModel):
    """The outcome of re-checking a topic's cards."""

    topic_uuid: UUID | None = None
    topic_title: str = ""
    results: list[CardRevalidation] = Field(default_factory=list)
    source_snapshot: str = ""
    retrieval_trace_id: str = ""
    warnings: list[str] = Field(default_factory=list)

    @property
    def stale_count(self) -> int:
        stale = RevalidationOutcome.STALE_UNSUPPORTED
        return sum(1 for r in self.results if r.outcome is stale)

    @property
    def protected_count(self) -> int:
        return sum(
            1
            for r in self.results
            if r.outcome is RevalidationOutcome.PROTECTED_STUDENT_EDIT
        )


class PersonalCardRequest(BaseModel):
    """A card the student wrote themselves.

    Accepted with no sources and no pretence of having any. A personal card is
    a legitimate study aid and it is not evidence about what the course
    teaches, so it is labelled rather than quietly promoted.
    """

    student_uuid: UUID
    course_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    topic_title: str = ""
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=4000)
    explanation: str = Field(default="", max_length=4000)
    card_type: CardType = CardType.FACTUAL
    difficulty: CardDifficulty = CardDifficulty.MEDIUM
    source_refs: list[SourceCitation] = Field(default_factory=list)
    correlation_id: str | None = None


AssetRequest.model_rebuild()
