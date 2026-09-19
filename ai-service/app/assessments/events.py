"""Assessment evidence, and what happens when a question turns out to be wrong.

A scored answer is the strongest observation this product makes about what a
student knows. It is still one observation, and this module's job is to
describe it accurately enough that Phase 8 can weigh it - and to be able to
take it back.

**Validity is the field that matters.** A question found ambiguous in March
gave out marks in January, and those marks became evidence. The honest
response is not to delete the evidence, which would rewrite a past nobody can
audit, but to mark it invalid so that Phase 8 recomputes without it and the
history still says what happened. Three states carry that:

- `valid` - a clean answer to a question that passed every check.
- `disputed` - the question has been reported, or the gate flagged it. Not an
  admission that anything is wrong; most reports are not upheld. But
  continuing to treat it as unquestionable while it is under review is the
  quiet failure this state exists to prevent.
- `invalid` - the question is confirmed broken. The evidence stays in the
  record and stops counting.

The event type is the one Phase 5 defined and Phase 6 extended, not a third.
Phase 8 should have one stream to read, with one validity rule.

Nothing here computes mastery. `score` on an event is the mark for one
question, which is a fact; what it implies is a judgement, and it needs more
than one question to make.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import structlog

from app.assessments.policy import AssessmentPolicy, get_policy
from app.assessments.schemas import (
    AssessmentType,
    AttemptSnapshot,
    EvidenceValidity,
    InvalidationOutcome,
    InvalidationRequest,
    Question,
    QuestionEvaluation,
    QuestionReport,
    QuestionValidity,
    ReportOutcome,
)
from app.tutor.schemas import (
    CorrectnessState,
    EvidenceEventProposal,
    EvidenceSource,
    EvidenceStrength,
    LearningEvidenceType,
)

logger = structlog.get_logger(__name__)


# Which evidence source each assessment type reports as. Kept distinct so Phase
# 8 can weigh a quality-gated topic quiz above a lesson-embedded check without
# reading metadata to find out which it has.
_SOURCES: dict[AssessmentType, EvidenceSource] = {
    AssessmentType.KNOWLEDGE_CHECK: EvidenceSource.LESSON_KNOWLEDGE_CHECK,
    AssessmentType.TOPIC_QUIZ: EvidenceSource.TOPIC_QUIZ,
    AssessmentType.CUMULATIVE_QUIZ: EvidenceSource.CUMULATIVE_QUIZ,
    AssessmentType.REVISION_QUIZ: EvidenceSource.REVISION_QUIZ,
    AssessmentType.MOCK_EXAM: EvidenceSource.REVISION_QUIZ,
}


def _strength(
    question: Question,
    evaluation: QuestionEvaluation,
    assessment_type: AssessmentType,
    policy: AssessmentPolicy,
) -> EvidenceStrength:
    """How much one marked answer is worth.

    STRONG is reachable here, and only here in the whole product: a correct,
    unaided answer to a quality-gated question on a scored quiz is the best
    evidence this system collects. Everything that undermines that - a hint, a
    shaky question, a badly-read source, a partial mark - pulls it down, and a
    knowledge check never reaches it at all because a question asked
    mid-explanation is a learning aid rather than a measurement.
    """
    if evaluation.correctness in {
        CorrectnessState.NOT_ANSWERED,
        CorrectnessState.UNCLEAR,
    }:
        return EvidenceStrength.NONE

    if evaluation.correctness is CorrectnessState.INCORRECT:
        # A wrong answer is real evidence of a gap. It is not a measurement of
        # knowledge, and it is what makes misconception repair possible.
        return EvidenceStrength.WEAK

    scored = assessment_type in policy.evidence.scored_types
    if not scored:
        # A lesson-embedded check. Phase 5 already established that these are
        # lower-strength, and this keeps the two phases agreeing.
        return EvidenceStrength.WEAK

    if evaluation.correctness is CorrectnessState.PARTIALLY_CORRECT:
        return EvidenceStrength.MODERATE

    strength = EvidenceStrength.STRONG

    if evaluation.hint_used:
        strength = EvidenceStrength.MODERATE
    if question.quality_confidence.value == "low":
        # An answer to a question the gate was unsure about is shaky evidence
        # however cleanly it was marked.
        strength = EvidenceStrength.MODERATE
    if evaluation.evidence_validity is not EvidenceValidity.VALID:
        strength = EvidenceStrength.WEAK
    if _source_quality(question) in {"low", "unusable"}:
        strength = EvidenceStrength.MODERATE

    return strength


def _source_quality(question: Question) -> str:
    """The weakest reliability among the question's sources.

    The weakest rather than the mean: a question is only as defensible as the
    worst page behind it, and averaging hides the page somebody will dispute.
    """
    if not question.source_refs:
        return "unknown"
    order = {"unusable": 0, "low": 1, "medium": 2, "high": 3}
    return min(
        (ref.reliability for ref in question.source_refs),
        key=lambda band: order.get(band, 3),
    )


def build_evidence_event(
    snapshot: AttemptSnapshot,
    question: Question,
    evaluation: QuestionEvaluation,
    elapsed_hours: float | None = None,
    policy: AssessmentPolicy | None = None,
) -> EvidenceEventProposal:
    """One marked answer, offered to Phase 8.

    Carries what happened and nothing about what it means. The metadata is what
    makes the observation usable later: without the skill type, the difficulty
    and the question's quality confidence, a consumer cannot tell a hard
    application question answered unaided from a recall item on a page the
    extractor barely read.
    """
    active = policy or get_policy()
    strength = _strength(question, evaluation, snapshot.assessment_type, active)

    event = EvidenceEventProposal(
        student_uuid=snapshot.student_uuid,
        course_uuid=snapshot.course_uuid,
        topic_uuid=question.topic_uuid,
        # The attempt is the session this observation belongs to.
        session_uuid=snapshot.attempt_uuid,
        quiz_uuid=snapshot.quiz_uuid,
        question_uuid=question.uuid,
        evidence_type=LearningEvidenceType.QUIZ_RESPONSE,
        evidence_source=_SOURCES.get(
            snapshot.assessment_type, EvidenceSource.TOPIC_QUIZ
        ),
        correctness=evaluation.correctness,
        strength=strength,
        score=evaluation.raw_score,
        max_score=evaluation.max_score,
        difficulty=question.difficulty.value,
        skill_type=question.skill_type.value,
        quality_confidence=question.quality_confidence.value,
        attempt_count=1,
        independent=not evaluation.hint_used,
        misconception_codes=[
            m.misconception_code for m in evaluation.misconceptions
        ],
        source_quality=_source_quality(question),
        occurred_at=evaluation.evaluated_at or datetime.now(UTC),
        validity=evaluation.evidence_validity.value,
        metadata={
            "assessment_type": snapshot.assessment_type.value,
            "question_type": question.question_type.value,
            "evaluator": evaluation.evaluator.value,
            "evaluation_confidence": f"{evaluation.evaluation_confidence:.2f}",
            "normalized_score": f"{evaluation.normalized_score:.4f}",
            "evaluator_version": evaluation.evaluator_version,
            "validator_version": question.validator_version,
            "elapsed_hours": (
                f"{elapsed_hours:.2f}" if elapsed_hours is not None else ""
            ),
            "delayed_retrieval": str(
                elapsed_hours is not None
                and elapsed_hours >= active.evidence.delayed_retrieval_hours
            ).lower(),
        },
    )

    logger.info(
        "assessments.evidence_event",
        attempt_uuid=str(snapshot.attempt_uuid),
        question_uuid=str(question.uuid),
        strength=strength.value,
        correctness=evaluation.correctness.value,
        validity=event.validity,
        skill_type=question.skill_type.value,
    )
    return event


def apply_report(
    report: QuestionReport, question: Question
) -> ReportOutcome:
    """What a student's report changes.

    Not an admission that the report is right - most are not upheld. What
    changes is that the question stops being delivered and its evidence enters
    `disputed` until somebody looks. The alternative, continuing to treat
    evidence as unquestionable while its question is under review, is a quiet
    way of being wrong at scale.
    """
    outcome = ReportOutcome(
        question_uuid=question.uuid,
        question_validity=QuestionValidity.REPORTED,
        evidence_validity=EvidenceValidity.DISPUTED,
        deliverable=False,
        note=(
            "Reported and held back from new quizzes. Existing evidence is "
            "marked disputed until it is reviewed."
        ),
    )

    logger.info(
        "assessments.question_reported",
        question_uuid=str(question.uuid),
        reason=report.reason.value,
    )
    return outcome


def invalidate(
    request: InvalidationRequest, question: Question
) -> InvalidationOutcome:
    """Confirm a question is broken.

    Nothing is deleted. The question stops being delivered, its evidence turns
    invalid, and the history stays readable - which is what lets Phase 8
    recompute rather than being handed a different past.
    """
    outcome = InvalidationOutcome(
        question_uuid=question.uuid,
        question_validity=QuestionValidity.INVALID,
        deliverable=False,
        invalidated_evidence_uuids=list(request.affected_evidence_uuids),
        evidence_validity=EvidenceValidity.INVALID,
        # A quiz whose score included a broken question is worth recomputing,
        # because the student's mark should not depend on an item nobody
        # stands behind.
        rescore_required=request.rescore_attempts
        and bool(request.affected_evidence_uuids),
        note=request.note
        or "Confirmed invalid. Existing evidence is retained and excluded.",
    )

    logger.info(
        "assessments.question_invalidated",
        question_uuid=str(question.uuid),
        reason=request.reason.value,
        affected_evidence=len(request.affected_evidence_uuids),
        rescore_required=outcome.rescore_required,
    )
    return outcome


def invalidate_events(
    events: list[EvidenceEventProposal],
    question_uuid: UUID,
    validity: EvidenceValidity = EvidenceValidity.INVALID,
) -> list[EvidenceEventProposal]:
    """Re-mark the evidence a broken question produced.

    Returns copies with the new validity rather than mutating, so a caller
    comparing before and after has both - which is the whole point of keeping
    an audit trail instead of a current value.
    """
    updated: list[EvidenceEventProposal] = []
    for event in events:
        if event.question_uuid == question_uuid:
            updated.append(event.model_copy(update={"validity": validity.value}))
        else:
            updated.append(event)
    return updated


def valid_events(events: list[EvidenceEventProposal]) -> list[EvidenceEventProposal]:
    """The events Phase 8 should actually consume."""
    return [
        event
        for event in events
        if event.validity == EvidenceValidity.VALID.value
    ]


def summarise(events: list[EvidenceEventProposal]) -> dict[str, int]:
    """Counts for metrics and logging.

    Counts rather than scores. A summary reporting "72%" would be a mastery
    calculation wearing a different name.
    """
    return {
        "events": len(events),
        "valid": sum(1 for e in events if e.validity == "valid"),
        "disputed": sum(1 for e in events if e.validity == "disputed"),
        "invalid": sum(1 for e in events if e.validity == "invalid"),
        "correct": sum(
            1 for e in events if e.correctness is CorrectnessState.CORRECT
        ),
        "strong": sum(1 for e in events if e.strength is EvidenceStrength.STRONG),
        "misconceptions": sum(1 for e in events if e.misconception_codes),
    }
