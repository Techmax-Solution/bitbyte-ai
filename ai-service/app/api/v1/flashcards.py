"""Flashcard and study-asset endpoints."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.deps import require_internal_auth
from app.core.database import session_scope
from app.flashcards import lifecycle
from app.flashcards import review as review_ops
from app.flashcards.assets import build_asset
from app.flashcards.generation import create_personal_card, generate_from_db
from app.flashcards.queue import build_queue
from app.flashcards.schemas import (
    AssetRequest,
    AssetResult,
    Flashcard,
    FlashcardReview,
    FlashcardReviewState,
    GenerationResult,
    PersonalCardRequest,
    RevalidationRequest,
    RevalidationResult,
    ReviewOutcome,
    ReviewQueue,
    ReviewQueueRequest,
    ReviewSessionState,
    ReviewSessionSummary,
    ReviewSubmission,
    TopicCardRequest,
)
from app.tutor.evidence import gather_topic_evidence
from app.tutor.schemas import ConfirmedTopicContext

router = APIRouter(prefix="/flashcards", tags=["flashcards"])


class ReviewRequest(BaseModel):
    """Submit one rating."""

    state: FlashcardReviewState
    submission: ReviewSubmission
    card: Flashcard | None = None
    correlation_id: str | None = None


class SessionReviewRequest(ReviewRequest):
    session: ReviewSessionState


class SessionReviewResponse(BaseModel):
    session: ReviewSessionState
    outcome: ReviewOutcome


class SessionSummaryRequest(BaseModel):
    session: ReviewSessionState
    reviews: list[FlashcardReview] = Field(default_factory=list)
    states: list[FlashcardReviewState] = Field(default_factory=list)
    cards: list[Flashcard] = Field(default_factory=list)
    correlation_id: str | None = None


class ResumeRequest(BaseModel):
    session: ReviewSessionState


class ResumeResponse(BaseModel):
    session: ReviewSessionState
    remaining_card_uuids: list[str] = Field(default_factory=list)
    progress: dict = Field(default_factory=dict)


class PersonalCardResponse(BaseModel):
    card: Flashcard


class InitialStatesRequest(BaseModel):
    """Fresh schedule state for newly stored cards."""

    cards: list[Flashcard] = Field(default_factory=list)
    student_uuid: str | None = None


class InitialStatesResponse(BaseModel):
    states: list[FlashcardReviewState] = Field(default_factory=list)


@router.post("/generate", dependencies=[Depends(require_internal_auth)])
async def generate(request: TopicCardRequest) -> GenerationResult:
    """Build cards for one confirmed topic."""
    with session_scope() as db:
        return generate_from_db(db, request)


@router.post("/personal", dependencies=[Depends(require_internal_auth)])
async def personal(request: PersonalCardRequest) -> PersonalCardResponse:
    """Store a card the student wrote."""
    return PersonalCardResponse(card=create_personal_card(request))


@router.post("/revalidate", dependencies=[Depends(require_internal_auth)])
async def revalidate(request: RevalidationRequest) -> RevalidationResult:
    """Re-check a topic's cards against the material as it stands now."""
    topic = ConfirmedTopicContext(
        topic_uuid=request.topic_uuid,
        title=request.topic_title,
        course_map_version=request.course_map_version,
        important_concepts=request.important_concepts,
    )
    with session_scope() as db:
        evidence = gather_topic_evidence(db, request.course_uuid, topic)
    return lifecycle.revalidate(request, evidence)


@router.post("/assets", dependencies=[Depends(require_internal_auth)])
async def asset(request: AssetRequest) -> AssetResult:
    """Build one study asset, on demand."""
    topic = ConfirmedTopicContext(
        topic_uuid=request.topic_uuid,
        title=request.topic_title,
        course_map_version=request.course_map_version,
        important_concepts=request.important_concepts,
        learning_objectives=request.learning_objectives,
    )
    with session_scope() as db:
        evidence = gather_topic_evidence(db, request.course_uuid, topic)
    return build_asset(request, evidence)


@router.post("/queue", dependencies=[Depends(require_internal_auth)])
async def queue(request: ReviewQueueRequest) -> ReviewQueue:
    """The cards to review now, ordered and cut to the time available."""
    return build_queue(request)


@router.post("/reviews", dependencies=[Depends(require_internal_auth)])
async def submit(request: ReviewRequest) -> ReviewOutcome:
    """Apply one rating and compute the next due date."""
    return review_ops.submit_review(request.state, request.submission, request.card)


@router.post("/reviews/session", dependencies=[Depends(require_internal_auth)])
async def submit_in_session(request: SessionReviewRequest) -> SessionReviewResponse:
    """Apply one rating inside a running review session."""
    session, outcome = review_ops.submit_in_session(
        request.session, request.state, request.submission, request.card
    )
    return SessionReviewResponse(session=session, outcome=outcome)


@router.post("/reviews/resume", dependencies=[Depends(require_internal_auth)])
async def resume(request: ResumeRequest) -> ResumeResponse:
    """Pick up an interrupted session."""
    session, progress = review_ops.resume_session(request.session)
    return ResumeResponse(
        session=session,
        remaining_card_uuids=[str(u) for u in session.remaining_card_uuids],
        progress=progress.model_dump(),
    )


@router.post("/reviews/summary", dependencies=[Depends(require_internal_auth)])
async def summary(request: SessionSummaryRequest) -> ReviewSessionSummary:
    """How a review session went."""
    return review_ops.summarise_session(
        request.session,
        request.reviews,
        states=request.states,
        cards=request.cards,
    )


@router.post("/states", dependencies=[Depends(require_internal_auth)])
async def initial_states(request: InitialStatesRequest) -> InitialStatesResponse:
    """Fresh schedule state for newly generated cards."""
    return InitialStatesResponse(
        states=review_ops.initial_states_for(request.cards)
    )


@router.get("/policy", dependencies=[Depends(require_internal_auth)])
async def policy() -> dict:
    """The policy and scheduler in force."""
    from app.flashcards.policy import get_policy
    from app.flashcards.schemas import SCHEDULER_VERSION

    active = get_policy()
    return {
        "policy_version": active.version,
        "scheduler_version": SCHEDULER_VERSION,
        "requested_retention": active.scheduler.requested_retention,
        "maximum_interval_days": active.scheduler.maximum_interval_days,
        "learning_steps_minutes": list(active.scheduler.learning_steps_minutes),
        "new_cards_per_session": active.queue.new_cards_per_session,
        "new_cards_per_day": active.queue.new_cards_per_day,
        "max_cards_per_topic": active.generation.max_cards_per_topic,
        "minimum_answer_support": active.quality.minimum_answer_support,
        "delayed_retrieval_hours": active.evidence.delayed_retrieval_hours,
    }
