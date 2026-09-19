"""The question bank over time."""

from __future__ import annotations

import structlog

from app.assessments.policy import AssessmentPolicy, get_policy, meets_reliability
from app.assessments.schemas import (
    Question,
    QuestionRevalidation,
    QuestionRevalidationRequest,
    QuestionValidity,
    RejectionReason,
    RevalidationResult,
    SourceCitation,
)
from app.assessments.validation import citations_resolve
from app.tutor.concepts import concept_present, stems
from app.tutor.evidence import TopicEvidence

logger = structlog.get_logger(__name__)


def _checked_claim(question: Question) -> str:
    """The text whose survival decides whether the question still stands."""
    if question.expected_answer.strip(" .").lower() in {"true", "false"}:
        return question.explanation
    return question.expected_answer


def _states_answer(
    text: str, answer_keys: set[str], subject: str, policy: AssessmentPolicy
) -> bool:
    """Whether one passage still states this answer, about this concept."""
    if subject and not concept_present(subject, text):
        return False
    return (
        len(answer_keys & stems(text)) / len(answer_keys)
        >= policy.quality.minimum_answer_support
    )


def _still_stated(
    question: Question, evidence: TopicEvidence, policy: AssessmentPolicy
) -> bool:
    """Whether the current material still says what the answer key says."""
    if not evidence.supporting:
        return False
    answer_keys = stems(_checked_claim(question))
    if not answer_keys:
        return False
    return any(
        _states_answer(result.text, answer_keys, question.topic_title, policy)
        for result in evidence.supporting
    )


def _rematch(question: Question, evidence: TopicEvidence) -> list[SourceCitation]:
    """Point a question at the chunks carrying its answer today."""
    answer_keys = stems(_checked_claim(question))
    if not answer_keys:
        return []
    subject = question.topic_title
    matched = [
        result
        for result in evidence.supporting
        if (not subject or concept_present(subject, result.text))
        and len(answer_keys & stems(result.text)) / len(answer_keys) >= 0.6
    ]
    return [SourceCitation.from_search_result(r) for r in matched[:3]]


def revalidate_question(
    question: Question,
    request: QuestionRevalidationRequest,
    evidence: TopicEvidence,
    policy: AssessmentPolicy | None = None,
) -> QuestionRevalidation:
    """Re-check one question against the material as it stands now."""
    active = policy or get_policy()

    if request.topic.excluded:
        return QuestionRevalidation(
            question_uuid=question.uuid,
            validity_status=QuestionValidity.SUSPENDED,
            deliverable=False,
            source_refs=list(question.source_refs),
            note="the topic was excluded from the confirmed course map",
        )

    if question.validity_status in {
        QuestionValidity.INVALID,
        QuestionValidity.REPORTED,
    }:
        # Out of circulation for a non-source reason; re-checking does not restore it.
        return QuestionRevalidation(
            question_uuid=question.uuid,
            validity_status=question.validity_status,
            deliverable=False,
            source_refs=list(question.source_refs),
            note="held back for a reason unrelated to its sources",
        )

    refs = list(question.source_refs)
    removed = 0

    if request.active_chunk_uuids is not None:
        refs, removed = citations_resolve(
            question.source_refs, set(request.active_chunk_uuids)
        )
        if not refs:
            # Before retiring it, check the claim is not still made elsewhere:
            # a reprocessed file keeps its content and loses its identifiers.
            refs = _rematch(question, evidence)
            if refs and _still_stated(question, evidence, active):
                logger.info(
                    "assessments.question_rematched",
                    question_uuid=str(question.uuid),
                    new_refs=len(refs),
                )
                return QuestionRevalidation(
                    question_uuid=question.uuid,
                    validity_status=QuestionValidity.VALIDATED,
                    deliverable=True,
                    source_refs=refs,
                    removed_source_count=removed,
                    note="the material moved; references were re-pointed",
                )

            logger.info(
                "assessments.question_unsupported",
                question_uuid=str(question.uuid),
                removed_sources=removed,
            )
            return QuestionRevalidation(
                question_uuid=question.uuid,
                validity_status=QuestionValidity.SUPERSEDED,
                deliverable=False,
                source_refs=[],
                removed_source_count=removed,
                reasons=[RejectionReason.UNSUPPORTED_ANSWER],
                note="every source behind this question has been removed",
            )

    if not _still_stated(question, evidence, active):
        return QuestionRevalidation(
            question_uuid=question.uuid,
            validity_status=QuestionValidity.NEEDS_REVIEW,
            deliverable=False,
            source_refs=refs,
            removed_source_count=removed,
            reasons=[RejectionReason.UNSUPPORTED_ANSWER],
            note="the current material no longer states this answer",
        )

    if evidence.has_conflict:
        return QuestionRevalidation(
            question_uuid=question.uuid,
            validity_status=QuestionValidity.NEEDS_REVIEW,
            deliverable=False,
            source_refs=refs,
            removed_source_count=removed,
            reasons=[RejectionReason.SOURCE_CONFLICT],
            note="sources now disagree about this topic",
        )

    if refs and not any(
        meets_reliability(ref.reliability, active.quality.minimum_source_reliability)
        for ref in refs
    ):
        return QuestionRevalidation(
            question_uuid=question.uuid,
            validity_status=QuestionValidity.NEEDS_REVIEW,
            deliverable=False,
            source_refs=refs,
            removed_source_count=removed,
            reasons=[RejectionReason.LOW_SOURCE_CONFIDENCE],
            note="the remaining sources were read too poorly to key from",
        )

    return QuestionRevalidation(
        question_uuid=question.uuid,
        validity_status=QuestionValidity.VALIDATED,
        deliverable=True,
        source_refs=refs,
        removed_source_count=removed,
        note="references updated" if removed else "",
    )


def revalidate(
    request: QuestionRevalidationRequest,
    evidence: TopicEvidence,
    policy: AssessmentPolicy | None = None,
) -> RevalidationResult:
    """Re-check every question on a topic."""
    active = policy or get_policy()
    results = [
        revalidate_question(question, request, evidence, active)
        for question in request.questions
    ]

    result = RevalidationResult(
        topic_uuid=request.topic.topic_uuid,
        topic_title=request.topic.title,
        results=results,
        retrieval_trace_id=evidence.trace_id,
        warnings=list(evidence.warnings),
    )

    logger.info(
        "assessments.bank_revalidated",
        topic=request.topic.title,
        questions=len(request.questions),
        invalidated=result.invalidated_count,
    )
    return result


def apply_revalidation(
    question: Question, revalidation: QuestionRevalidation
) -> Question:
    """The question as it stands after re-checking."""
    return question.model_copy(
        update={
            "validity_status": revalidation.validity_status,
            "source_refs": list(revalidation.source_refs),
        }
    )


def deliverable(questions: list[Question]) -> list[Question]:
    """The subset of a bank that may be put in front of a student."""
    return [question for question in questions if question.is_deliverable]


def recently_seen(
    questions: list[Question], recent_fingerprints: list[str]
) -> list[Question]:
    """Questions this student has been asked lately."""
    recent = set(recent_fingerprints)
    return [q for q in questions if q.fingerprint and q.fingerprint in recent]
