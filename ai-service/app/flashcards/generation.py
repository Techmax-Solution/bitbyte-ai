"""The card generation pipeline."""

from __future__ import annotations

import uuid as uuid_module
from datetime import UTC, datetime

import structlog
from sqlalchemy.orm import Session

from app.flashcards.candidates import build_candidates, explanatory_words
from app.flashcards.policy import FlashcardPolicy, get_policy
from app.flashcards.quality import DuplicateIndex, validate
from app.flashcards.schemas import (
    CardOrigin,
    CardStatus,
    CardType,
    Flashcard,
    FlashcardCandidate,
    GenerationResult,
    GenerationStatus,
    PersonalCardRequest,
    RejectedCandidate,
    TopicCardRequest,
    ValidationOutcome,
)
from app.retrieval.evidence import ReasonCode, SupportStatus
from app.tutor.evidence import TopicEvidence, gather_topic_evidence
from app.tutor.schemas import ConfirmedTopicContext, ContentProvenance

logger = structlog.get_logger(__name__)


# Each maps to a different message and a different thing for the student to do.
_BLOCKED: dict[ReasonCode, GenerationStatus] = {
    ReasonCode.NO_RESULTS: GenerationStatus.MISSING_SOURCE_COVERAGE,
    ReasonCode.TOPIC_ABSENT: GenerationStatus.MISSING_SOURCE_COVERAGE,
    ReasonCode.MENTION_WITHOUT_EXPLANATION: (
        GenerationStatus.INSUFFICIENT_INSTRUCTIONAL_EVIDENCE
    ),
    ReasonCode.IN_SCOPE_NOT_TAUGHT: GenerationStatus.MISSING_SOURCE_COVERAGE,
    ReasonCode.UNRELIABLE_EXTRACTION: GenerationStatus.BLOCKED_LOW_CONFIDENCE,
}

# A comparison card beats a fourth recall, so truncation is not by arrival order.
_TYPE_VALUE: dict[CardType, int] = {
    CardType.COMPARISON: 5,
    CardType.MISCONCEPTION: 4,
    CardType.APPLICATION: 4,
    CardType.CONCEPTUAL: 3,
    CardType.PROCEDURAL: 3,
    CardType.FACTUAL: 1,
}


def _blocked_result(
    request: TopicCardRequest, evidence: TopicEvidence
) -> GenerationResult:
    """Why no cards could be made, in the student's terms."""
    assessment = evidence.assessment
    status = _BLOCKED.get(
        assessment.reason_code, GenerationStatus.INSUFFICIENT_INSTRUCTIONAL_EVIDENCE
    )

    topic = request.topic_title
    in_scope = request.scope_status in {"confirmed_scope", "probable_scope"} or (
        assessment.reason_code is ReasonCode.IN_SCOPE_NOT_TAUGHT
    )

    if assessment.reason_code is ReasonCode.IN_SCOPE_NOT_TAUGHT:
        message = (
            f"{topic} is listed in your course scope, but the uploaded "
            f"materials do not yet include content to build cards from."
        )
    elif assessment.reason_code is ReasonCode.MENTION_WITHOUT_EXPLANATION:
        message = (
            f"{topic} appears in your uploaded material, but the source does "
            f"not explain it in enough detail to make cards from."
        )
    elif assessment.reason_code is ReasonCode.UNRELIABLE_EXTRACTION:
        message = (
            f"Material about {topic} was found, but the relevant pages were "
            f"not extracted clearly enough to build cards from."
        )
    else:
        message = (
            f"Your uploaded course materials do not contain enough information "
            f"about {topic} to build cards from."
        )

    logger.info(
        "flashcards.generation_blocked",
        topic=topic,
        status=status.value,
        reason_code=assessment.reason_code.value,
        support_status=assessment.support_status.value,
    )
    return GenerationResult(
        status=status,
        topic_uuid=request.topic_uuid,
        topic_title=topic,
        message=message,
        reason_code=assessment.reason_code.value,
        support_status=assessment.support_status.value,
        topic_in_scope=in_scope,
        retrieval_trace_id=evidence.trace_id,
        warnings=list(evidence.warnings),
    )


def _select(
    accepted: list[tuple[FlashcardCandidate, ValidationOutcome]],
    ceiling: int,
    policy: FlashcardPolicy,
) -> list[tuple[FlashcardCandidate, ValidationOutcome]]:
    """Cut a candidate set down to a deck worth reviewing."""
    limits = policy.generation
    ordered = sorted(
        accepted,
        key=lambda pair: (
            -_TYPE_VALUE.get(pair[0].card_type, 1),
            # So a conflicted card never displaces a clean one.
            0 if pair[1] is ValidationOutcome.VALID else 1,
        ),
    )

    per_type: dict[CardType, int] = {}
    selected: list[tuple[FlashcardCandidate, ValidationOutcome]] = []
    for candidate, outcome in ordered:
        if len(selected) >= ceiling:
            break
        used = per_type.get(candidate.card_type, 0)
        if used >= limits.max_cards_per_type:
            continue
        per_type[candidate.card_type] = used + 1
        selected.append((candidate, outcome))
    return selected


def _to_card(
    candidate: FlashcardCandidate,
    outcome: ValidationOutcome,
    request: TopicCardRequest,
    evidence: TopicEvidence,
) -> Flashcard:
    now = datetime.now(UTC)
    return Flashcard(
        student_uuid=request.student_uuid,
        course_uuid=request.course_uuid,
        topic_uuid=request.topic_uuid,
        topic_title=request.topic_title,
        card_type=candidate.card_type,
        question=candidate.question,
        answer=candidate.answer,
        explanation=candidate.explanation,
        difficulty=candidate.difficulty,
        provenance_type=candidate.provenance_type,
        source_refs=list(candidate.source_refs),
        origin=CardOrigin.AI_GENERATED,
        student_edited=False,
        # Published as needing review rather than silently accepted or dropped.
        status=(
            CardStatus.ACTIVE
            if outcome is ValidationOutcome.VALID
            else CardStatus.NEEDS_REVIEW
        ),
        validity_status=outcome,
        source_sentence=candidate.source_sentence,
        origin_key=candidate.origin_key,
        source_snapshot=evidence.source_snapshot,
        created_at=now,
        updated_at=now,
    )


def generate_for_topic(
    request: TopicCardRequest,
    evidence: TopicEvidence,
    policy: FlashcardPolicy | None = None,
) -> GenerationResult:
    """Build cards for one confirmed topic from evidence already gathered."""
    active = policy or get_policy()

    if not evidence.is_teachable:
        return _blocked_result(request, evidence)

    # Cards from disputed material are flagged: asserting one side is false certainty.
    has_conflict = evidence.support_status is SupportStatus.CONFLICTING

    candidates = build_candidates(
        evidence,
        request.topic_title,
        important_concepts=request.important_concepts,
        sibling_titles=request.sibling_topic_titles,
        policy=active,
    )
    if not candidates:
        logger.info(
            "flashcards.no_testable_concepts",
            topic=request.topic_title,
            supporting=len(evidence.supporting),
        )
        return GenerationResult(
            status=GenerationStatus.NO_TESTABLE_CONCEPTS,
            topic_uuid=request.topic_uuid,
            topic_title=request.topic_title,
            message=(
                f"Your materials mention {request.topic_title} but do not state "
                f"anything about it in a form a card can test."
            ),
            support_status=evidence.support_status.value,
            topic_in_scope=True,
            retrieval_trace_id=evidence.trace_id,
            warnings=list(evidence.warnings),
        )

    source_texts = {r.chunk_uuid: r.text for r in evidence.supporting}
    reliability = {r.chunk_uuid: r.reliability for r in evidence.supporting}

    index = DuplicateIndex(active.quality)
    for existing in request.existing_cards:
        if existing.status in {CardStatus.ACTIVE, CardStatus.NEEDS_REVIEW}:
            index.add_card(existing)

    accepted: list[tuple[FlashcardCandidate, ValidationOutcome]] = []
    rejected: list[RejectedCandidate] = []

    for candidate in candidates:
        validation = validate(
            candidate,
            source_texts,
            reliability=reliability,
            index=index,
            topic_title=request.topic_title,
            has_conflict=has_conflict,
            policy=active,
        )
        if not validation.is_publishable:
            rejected.append(
                RejectedCandidate(
                    question=candidate.question,
                    card_type=candidate.card_type,
                    reasons=validation.reasons,
                    notes=validation.notes,
                )
            )
            continue
        # So the rest of this same batch cannot duplicate it.
        index.add_candidate(candidate)
        accepted.append((candidate, validation.outcome))

    ceiling = active.generation.ceiling_for(
        explanatory_words(evidence), len(evidence.supporting)
    )
    if request.max_cards is not None:
        ceiling = min(ceiling, max(1, request.max_cards))

    selected = _select(accepted, ceiling, active)
    cards = [_to_card(c, outcome, request, evidence) for c, outcome in selected]

    # "Could have made nine, made five" is information. Identified by identity,
    # because selection reorders and a positional slice would name the wrong ones.
    chosen = {id(candidate) for candidate, _ in selected}
    for candidate, _ in accepted:
        if id(candidate) in chosen:
            continue
        rejected.append(
            RejectedCandidate(
                question=candidate.question,
                card_type=candidate.card_type,
                reasons=[],
                notes=["cut by the per-topic or per-type limit"],
            )
        )

    warnings = list(evidence.warnings)
    if has_conflict:
        warnings.append("sources_disagree")

    logger.info(
        "flashcards.generated",
        topic=request.topic_title,
        trigger=request.trigger.value,
        candidates=len(candidates),
        accepted=len(cards),
        rejected=len(rejected),
        ceiling=ceiling,
        types=sorted({c.card_type.value for c in cards}),
    )
    return GenerationResult(
        status=GenerationStatus.GENERATED,
        topic_uuid=request.topic_uuid,
        topic_title=request.topic_title,
        cards=cards,
        rejected=rejected,
        support_status=evidence.support_status.value,
        topic_in_scope=True,
        candidates_considered=len(candidates),
        source_snapshot=evidence.source_snapshot,
        retrieval_trace_id=evidence.trace_id,
        warnings=sorted(set(warnings)),
    )


def generate_from_db(
    session: Session,
    request: TopicCardRequest,
    policy: FlashcardPolicy | None = None,
) -> GenerationResult:
    """Retrieve this topic's evidence and generate, in one call."""
    topic = ConfirmedTopicContext(
        topic_uuid=request.topic_uuid,
        title=request.topic_title,
        course_map_version=request.course_map_version,
        coverage_status=request.coverage_status,
        scope_status=request.scope_status,
        important_concepts=request.important_concepts,
        learning_objectives=request.learning_objectives,
    )
    evidence = gather_topic_evidence(session, request.course_uuid, topic)
    return generate_for_topic(request, evidence, policy)


def create_personal_card(request: PersonalCardRequest) -> Flashcard:
    """Store a card the student wrote themselves."""
    now = datetime.now(UTC)
    return Flashcard(
        uuid=uuid_module.uuid4(),
        student_uuid=request.student_uuid,
        course_uuid=request.course_uuid,
        topic_uuid=request.topic_uuid,
        topic_title=request.topic_title,
        card_type=request.card_type,
        question=request.question.strip(),
        answer=request.answer.strip(),
        explanation=request.explanation.strip(),
        difficulty=request.difficulty,
        # Linking a page is not the page supporting the claim. This label is what
        # stops a personal mnemonic being weighed as lecturer evidence.
        provenance_type=ContentProvenance.STUDENT_CREATED,
        source_refs=list(request.source_refs),
        origin=CardOrigin.STUDENT_CREATED,
        student_edited=True,
        status=CardStatus.ACTIVE,
        validity_status=ValidationOutcome.VALID,
        created_at=now,
        updated_at=now,
    )
