"""Flashcard and study-asset contracts."""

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

# Shared with Phase 5. Carries identifiers, not a string, so it re-checks.
SourceCitation = LessonCitation

# Bumped when generation changes what is produced, so a card stays explainable.
GENERATION_VERSION = "1.0.0"

# Bumped when asset generation changes shape or content.
ASSET_VERSION = "1.0.0"

# Algorithm plus parameters, so an old schedule stays explainable.
SCHEDULER_VERSION = "fsrs-v1.0.0"


# --- vocabulary -------------------------------------------------------------------


class CardType(str, Enum):
    """What kind of retrieval a card asks for."""

    FACTUAL = "factual"
    CONCEPTUAL = "conceptual"
    PROCEDURAL = "procedural"
    APPLICATION = "application"
    MISCONCEPTION = "misconception"
    COMPARISON = "comparison"


class CardStatus(str, Enum):
    """Where a card stands."""

    DRAFT = "draft"
    ACTIVE = "active"
    NEEDS_REVIEW = "needs_review"
    INVALID = "invalid"
    STALE = "stale"
    ARCHIVED = "archived"
    DELETED = "deleted"


class CardOrigin(str, Enum):
    """Who wrote the card."""

    AI_GENERATED = "ai_generated"
    STUDENT_CREATED = "student_created"
    AI_GENERATED_STUDENT_EDITED = "ai_generated_student_edited"


class CardDifficulty(str, Enum):
    """How much retrieval effort a card demands."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ValidationOutcome(str, Enum):
    """What the quality gate decided."""

    VALID = "valid"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


class RejectionReason(str, Enum):
    """Why a candidate did not become a card."""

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
    """Whether cards could be made at all."""

    GENERATED = "generated"
    INSUFFICIENT_INSTRUCTIONAL_EVIDENCE = "insufficient_instructional_evidence"
    MISSING_SOURCE_COVERAGE = "missing_source_coverage"
    BLOCKED_LOW_CONFIDENCE = "blocked_low_confidence"
    BLOCKED_SOURCE_CONFLICT = "blocked_source_conflict"
    NO_TESTABLE_CONCEPTS = "no_testable_concepts"


class ReviewRating(int, Enum):
    """The student's own report of how recall went."""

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
    """Where a card sits in the scheduler's own lifecycle."""

    NEW = "new"
    LEARNING = "learning"
    REVIEW = "review"
    RELEARNING = "relearning"


class DueStatus(str, Enum):
    """Whether a card wants reviewing now."""

    NEW = "new"
    LEARNING = "learning"
    DUE = "due"
    OVERDUE = "overdue"
    NOT_DUE = "not_due"
    SUSPENDED = "suspended"


class ReviewContext(str, Enum):
    """What the review is for."""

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
    """How much detail an explanation goes into."""

    SIMPLE = "simple"
    STANDARD = "standard"
    DEEP = "deep"


class GenerationTrigger(str, Enum):
    """Why generation was asked for."""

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
    """One card, with the evidence behind it."""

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

    # Kept so a regeneration can tell whether the material actually changed.
    source_sentence: str = ""
    # Stable across regenerations, which is what lets a student's edit survive.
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
        """Whether this card may be presented as backed by the course."""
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
    """A card before the quality gate has seen it."""

    question: str
    answer: str
    explanation: str = ""
    card_type: CardType = CardType.FACTUAL
    difficulty: CardDifficulty = CardDifficulty.MEDIUM
    provenance_type: ContentProvenance = ContentProvenance.COURSE_SOURCE
    source_refs: list[SourceCitation] = Field(default_factory=list)
    source_sentence: str = ""
    origin_key: str = ""
    # So the support gate checks the right text, not the whole retrieval set.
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
    """A candidate that did not make it, and why."""

    question: str
    card_type: CardType
    reasons: list[RejectionReason] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# --- generation -------------------------------------------------------------------


class TopicCardRequest(BaseModel):
    """Ask for cards on one confirmed topic."""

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

    # So the duplicate gate can see what Laravel already holds.
    existing_cards: list[Flashcard] = Field(default_factory=list)
    max_cards: int | None = None
    correlation_id: str | None = None


class GenerationResult(BaseModel):
    """What one generation run produced."""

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
    """When one card should next come back, for one student."""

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
    # Days, fractional so learning steps can be minutes without a second unit.
    current_interval_days: float = 0.0
    # Stability is days until recall falls to target; difficulty is 1-10.
    stability: float = 0.0
    difficulty: float = 0.0
    learning_step: int = 0

    suspended: bool = False
    # Bounded: a replay guard, not an audit log. The audit log is Laravel's.
    applied_review_uuids: list[UUID] = Field(default_factory=list)

    @property
    def is_new(self) -> bool:
        return self.state is SchedulerState.NEW or self.review_count == 0


class ReviewSubmission(BaseModel):
    """One rating, submitted once."""

    review_uuid: UUID = Field(default_factory=uuid4)
    review_session_uuid: UUID | None = None
    card_uuid: UUID
    rating: ReviewRating
    reviewed_at: datetime
    # So a self-rating can be read alongside whether the answer was right.
    response_correct: bool | None = None
    hint_used: bool = False
    duration_ms: int | None = None
    context: ReviewContext = ReviewContext.NORMAL


class FlashcardReview(BaseModel):
    """One completed review, as history."""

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

    # The best number for telling durable retrieval from tapping through a deck.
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
    """Ask for a set of cards to review."""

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
    # So the queue can be traced back to the plan that asked for it.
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

    # Reported, not hidden: ninety due and ten minutes should be said out loud.
    deferred_count: int = 0
    topic_distribution: dict[str, int] = Field(default_factory=dict)
    course_distribution: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    generated_at: datetime | None = None

    @property
    def card_count(self) -> int:
        return len(self.cards)


class ReviewSessionState(BaseModel):
    """A review session in progress, held by Laravel between calls."""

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
    """Where the student is in the session."""

    card_index: int = 0
    total_cards: int = 0
    estimated_remaining_minutes: float = 0.0


class ReviewOutcome(BaseModel):
    """The result of one rating."""

    state: FlashcardReviewState
    review: FlashcardReview | None = None
    evidence_events: list = Field(default_factory=list)
    duplicate: bool = False
    progress: ReviewProgress | None = None
    warnings: list[str] = Field(default_factory=list)


class ReviewSessionSummary(BaseModel):
    """How a review session went."""

    session_uuid: UUID
    cards_reviewed: int = 0
    again_count: int = 0
    hard_count: int = 0
    good_count: int = 0
    easy_count: int = 0

    cards_remaining: int = 0
    completed: bool = False

    # An observation about this session, not a verdict on what they know.
    weak_concepts: list[str] = Field(default_factory=list)
    next_due_earliest: datetime | None = None
    next_due_latest: datetime | None = None
    evidence_events: list = Field(default_factory=list)
    scheduler_version: str = SCHEDULER_VERSION


# --- study assets -----------------------------------------------------------------


class AssetRequest(BaseModel):
    """Ask for one study asset."""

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
    # Used to order what is shown; Phase 6 computes no mastery of its own.
    weak_topic_titles: list[str] = Field(default_factory=list)
    due_topic_titles: list[str] = Field(default_factory=list)
    misconception_codes: list[str] = Field(default_factory=list)
    assessment_note: str = ""

    # Returned unchanged rather than regenerated when its key still matches.
    cached: StudyAsset | None = None
    correlation_id: str | None = None


class AssetSection(BaseModel):
    """One labelled part of an asset, with its own evidence."""

    heading: str
    body: str
    source_refs: list[SourceCitation] = Field(default_factory=list)
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE


class StudyAsset(BaseModel):
    """A generated study asset."""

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
    """Re-check existing cards against the material as it stands now."""

    course_uuid: UUID
    topic_uuid: UUID | None = None
    topic_title: str
    course_map_version: int = 0
    important_concepts: list[str] = Field(default_factory=list)

    cards: list[Flashcard] = Field(default_factory=list)
    # None means "do not check deletion"; an empty list means "nothing indexed".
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
    """A card the student wrote themselves."""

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
