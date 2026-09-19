"""What happens to cards when the material changes.

Files get deleted, replaced and reprocessed; topics get excluded; extraction
improves. A card generated in week three is a claim about a document, and when
the document goes the claim has to stop being presented as the lecturer's.

The rule is narrow and absolute: **a card whose every supporting source has
gone is no longer course-grounded.** It has not become wrong - the answer may
still be perfectly true - but nothing in the student's materials backs it any
more, and continuing to show it in a review queue as course content is a quiet
lie. It goes stale and leaves the queue until somebody revalidates it.

A card that loses *some* of its sources is a different case and is handled
differently: the references are updated and the card stays. Marking it stale
would throw away a well-sourced card because one of its two pages was
reorganised.

**Student edits are never overwritten.** A card the student has fixed is
theirs. Regeneration may produce a better version, and when it does the new
version is offered as a proposal alongside the old one rather than replacing
it. Silently reverting somebody's correction is the fastest way to teach them
that editing is pointless, and they stop.

Identity across regenerations comes from `origin_key`: the same claim read from
the same place produces the same key. Without it, a regenerated deck duplicates
every card it already had, which is the same failure the course map solved with
`origin_key` in Phase 3.
"""

from __future__ import annotations

import structlog

from app.flashcards.policy import FlashcardPolicy, get_policy, meets_reliability
from app.flashcards.quality import citations_resolve
from app.flashcards.schemas import (
    CardOrigin,
    CardRevalidation,
    CardStatus,
    Flashcard,
    FlashcardCandidate,
    RejectionReason,
    RevalidationOutcome,
    RevalidationRequest,
    RevalidationResult,
    ValidationOutcome,
)
from app.tutor.concepts import stems
from app.tutor.evidence import TopicEvidence
from app.tutor.schemas import ContentProvenance

logger = structlog.get_logger(__name__)


def _still_supported(
    card: Flashcard, evidence: TopicEvidence, policy: FlashcardPolicy
) -> bool:
    """Whether the current material still says what the card's answer says.

    Checked against everything retrieved for the topic now, not against the
    chunk the card originally cited. Reprocessing mints new chunk identifiers
    for the same pages, so identity comparison alone would call every card
    stale after a re-extraction that changed nothing.
    """
    if not evidence.supporting:
        return False
    corpus = " ".join(result.text for result in evidence.supporting)
    source_keys = stems(corpus)
    answer_keys = stems(card.answer)
    if not answer_keys:
        return False
    supported = len(answer_keys & source_keys) / len(answer_keys)
    return supported >= policy.quality.minimum_answer_support


def _rematch_citations(
    card: Flashcard, evidence: TopicEvidence
) -> list:
    """Point a card at the chunks that carry its answer today.

    Used after a re-extraction: the pages are the same, the chunk identifiers
    are not, and a card with a stale identifier is still well sourced in every
    sense that matters to a student.
    """
    answer_keys = stems(card.answer)
    if not answer_keys:
        return []
    matched = []
    for result in evidence.supporting:
        overlap = len(answer_keys & stems(result.text)) / len(answer_keys)
        if overlap >= 0.6:
            matched.append(result)
    from app.flashcards.schemas import SourceCitation

    return [SourceCitation.from_search_result(r) for r in matched[:3]]


def revalidate_card(
    card: Flashcard,
    request: RevalidationRequest,
    evidence: TopicEvidence,
    policy: FlashcardPolicy | None = None,
) -> CardRevalidation:
    """Re-check one card against the material as it stands now."""
    active = policy or get_policy()

    # A personal card answers to nobody's sources. It is the student's, it was
    # never presented as course-grounded, and material changes do not touch it.
    if card.origin is CardOrigin.STUDENT_CREATED:
        return CardRevalidation(
            card_uuid=card.uuid,
            outcome=RevalidationOutcome.STILL_VALID,
            status=card.status,
            source_refs=list(card.source_refs),
            notes=["personal card, not source-grounded"],
        )

    # The student removed the topic from their map. Their decision stands.
    if request.topic_excluded:
        return CardRevalidation(
            card_uuid=card.uuid,
            outcome=RevalidationOutcome.STALE_UNSUPPORTED,
            status=CardStatus.STALE,
            source_refs=list(card.source_refs),
            notes=["the topic was excluded from the confirmed course map"],
        )

    refs = list(card.source_refs)
    removed = 0

    if request.active_chunk_uuids is not None:
        active_chunks = set(request.active_chunk_uuids)
        refs, removed = citations_resolve(card.source_refs, active_chunks)

        if not refs:
            # Every page behind this card has gone. Before calling it stale,
            # check whether the same claim is still made somewhere - a
            # reprocessed file keeps its content and loses its identifiers.
            refs = _rematch_citations(card, evidence)
            if refs and _still_supported(card, evidence, active):
                logger.info(
                    "flashcards.card_rematched",
                    card_uuid=str(card.uuid),
                    new_refs=len(refs),
                )
                return CardRevalidation(
                    card_uuid=card.uuid,
                    outcome=RevalidationOutcome.SOURCES_UPDATED,
                    status=card.status,
                    source_refs=refs,
                    removed_source_count=removed,
                    notes=["the material moved; references were re-pointed"],
                )

            logger.info(
                "flashcards.card_stale",
                card_uuid=str(card.uuid),
                removed_sources=removed,
            )
            return CardRevalidation(
                card_uuid=card.uuid,
                outcome=RevalidationOutcome.STALE_UNSUPPORTED,
                status=CardStatus.STALE,
                source_refs=[],
                removed_source_count=removed,
                reasons=[RejectionReason.UNSUPPORTED_ANSWER],
                notes=["every source behind this card has been removed"],
            )

    # Some sources survive. Does the surviving material still say it?
    if not _still_supported(card, evidence, active):
        return CardRevalidation(
            card_uuid=card.uuid,
            outcome=RevalidationOutcome.ANSWER_CHANGED,
            status=CardStatus.NEEDS_REVIEW,
            source_refs=refs,
            removed_source_count=removed,
            reasons=[RejectionReason.UNSUPPORTED_ANSWER],
            notes=["the current material no longer states this answer"],
        )

    if evidence.has_conflict:
        return CardRevalidation(
            card_uuid=card.uuid,
            outcome=RevalidationOutcome.NEEDS_REVIEW,
            status=CardStatus.NEEDS_REVIEW,
            source_refs=refs,
            removed_source_count=removed,
            reasons=[RejectionReason.SOURCE_CONFLICT],
            notes=["sources now disagree about this topic"],
        )

    if refs and not any(
        meets_reliability(ref.reliability, active.quality.minimum_source_reliability)
        for ref in refs
    ):
        return CardRevalidation(
            card_uuid=card.uuid,
            outcome=RevalidationOutcome.NEEDS_REVIEW,
            status=CardStatus.NEEDS_REVIEW,
            source_refs=refs,
            removed_source_count=removed,
            reasons=[RejectionReason.LOW_SOURCE_CONFIDENCE],
            notes=["the remaining sources were read too poorly to rely on"],
        )

    outcome = (
        RevalidationOutcome.SOURCES_UPDATED
        if removed
        else RevalidationOutcome.STILL_VALID
    )
    status = card.status
    if status is CardStatus.STALE:
        # Material came back. A card that went stale for a deleted file is
        # usable again once the file is.
        status = CardStatus.ACTIVE
        outcome = RevalidationOutcome.COVERAGE_IMPROVED

    return CardRevalidation(
        card_uuid=card.uuid,
        outcome=outcome,
        status=status,
        source_refs=refs,
        removed_source_count=removed,
    )


def revalidate(
    request: RevalidationRequest,
    evidence: TopicEvidence,
    policy: FlashcardPolicy | None = None,
) -> RevalidationResult:
    """Re-check every card on a topic.

    Student-edited cards are checked for staleness like any other - a deleted
    source removes the grounding from an edited card too - but their content is
    never rewritten. What regeneration would have produced is offered as a
    proposal beside the student's version.
    """
    active = policy or get_policy()
    results: list[CardRevalidation] = []

    for card in request.cards:
        outcome = revalidate_card(card, request, evidence, active)

        protected = card.student_edited and card.origin in {
            CardOrigin.AI_GENERATED_STUDENT_EDITED,
            CardOrigin.STUDENT_CREATED,
        }
        if protected and outcome.outcome in {
            RevalidationOutcome.ANSWER_CHANGED,
            RevalidationOutcome.STILL_VALID,
            RevalidationOutcome.SOURCES_UPDATED,
        }:
            # The student's wording stands. Where the material now says
            # something different, that is offered rather than applied.
            outcome = outcome.model_copy(
                update={
                    "outcome": RevalidationOutcome.PROTECTED_STUDENT_EDIT,
                    "status": card.status,
                    "notes": [
                        *outcome.notes,
                        "student-edited: the stored version was left unchanged",
                    ],
                }
            )
        results.append(outcome)

    result = RevalidationResult(
        topic_uuid=request.topic_uuid,
        topic_title=request.topic_title,
        results=results,
        source_snapshot=evidence.source_snapshot,
        retrieval_trace_id=evidence.trace_id,
        warnings=list(evidence.warnings),
    )

    logger.info(
        "flashcards.revalidated",
        topic=request.topic_title,
        cards=len(request.cards),
        stale=result.stale_count,
        protected=result.protected_count,
    )
    return result


def apply_revalidation(
    card: Flashcard, revalidation: CardRevalidation
) -> Flashcard:
    """The card as it stands after re-checking.

    Returns a copy rather than mutating, so a caller comparing before and after
    has both. Content is never touched: revalidation changes a card's status
    and its references, never its question or answer.
    """
    return card.model_copy(
        update={
            "status": revalidation.status,
            "source_refs": list(revalidation.source_refs),
            "validity_status": (
                ValidationOutcome.NEEDS_REVIEW
                if revalidation.status is CardStatus.NEEDS_REVIEW
                else card.validity_status
            ),
        }
    )


def record_student_edit(
    card: Flashcard, question: str, answer: str, explanation: str = ""
) -> Flashcard:
    """Apply a student's edit to an AI-generated card.

    The origin changes rather than the card being replaced, so what happens to
    it later - protection from regeneration, weaker evidence weighting -
    follows from a field rather than from a caller remembering.
    """
    return card.model_copy(
        update={
            "question": question.strip(),
            "answer": answer.strip(),
            "explanation": explanation.strip(),
            "student_edited": True,
            "origin": (
                CardOrigin.AI_GENERATED_STUDENT_EDITED
                if card.origin is CardOrigin.AI_GENERATED
                else card.origin
            ),
            "card_version": card.card_version + 1,
            # An edited card is the student's claim, not the lecturer's, so it
            # stops carrying the course-source label even where the citations
            # remain attached for reference.
            "provenance_type": (
                ContentProvenance.STUDENT_CREATED
                if card.provenance_type is ContentProvenance.COURSE_SOURCE
                else card.provenance_type
            ),
        }
    )


def candidate_supersedes(
    card: Flashcard, candidate: FlashcardCandidate
) -> bool:
    """Whether a freshly generated candidate is a new version of this card.

    Matched on `origin_key`, which names the claim and where it was read rather
    than the words it was phrased in. Matching on text would fail the moment
    either side was reworded, which is exactly when the question is asked.
    """
    return bool(card.origin_key) and card.origin_key == candidate.origin_key
