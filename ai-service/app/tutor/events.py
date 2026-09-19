"""Learning evidence events."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import structlog

from app.tutor.evidence import TopicEvidence
from app.tutor.policy import PedagogyPolicy, get_policy
from app.tutor.schemas import (
    ContentProvenance,
    CorrectnessState,
    EvidenceEventProposal,
    EvidenceSource,
    EvidenceStrength,
    HintLevel,
    InteractionType,
    LearningEvidenceType,
    LearningSessionState,
    LessonStep,
    StepType,
    StudentAnswerEvaluation,
)

logger = structlog.get_logger(__name__)


# The type matters to Phase 8: retrieving and predicting are different
# achievements, and flattening them to "answered a question" loses that.
_EVIDENCE_TYPES: dict[StepType, LearningEvidenceType] = {
    StepType.RECALL: LearningEvidenceType.RECALL_RESPONSE,
    StepType.PREDICTION: LearningEvidenceType.PREDICTION_RESPONSE,
    StepType.CLASSIFICATION: LearningEvidenceType.APPLICATION_RESPONSE,
    StepType.WORKED_PROBLEM: LearningEvidenceType.APPLICATION_RESPONSE,
    StepType.KNOWLEDGE_CHECK: LearningEvidenceType.KNOWLEDGE_CHECK,
    StepType.REFLECTION: LearningEvidenceType.EXPLANATION_RESPONSE,
    StepType.MISCONCEPTION_REPAIR: LearningEvidenceType.APPLICATION_RESPONSE,
}

# Steps a student can only read. Nothing they do on one of these is evidence.
_PASSIVE_STEPS = frozenset(
    {
        StepType.GOAL,
        StepType.EXPLAIN,
        StepType.EXAMPLE,
        StepType.DIAGRAM,
        StepType.SUMMARY,
        StepType.CLOSE,
    }
)


def step_viewed_event(
    state: LearningSessionState,
    step: LessonStep,
) -> EvidenceEventProposal:
    """A step was shown and moved past."""
    return EvidenceEventProposal(
        student_uuid=state.student_uuid,
        course_uuid=state.course_uuid,
        topic_uuid=state.topic_uuid,
        session_uuid=state.session_uuid,
        step_uuid=step.uuid,
        evidence_type=LearningEvidenceType.STEP_VIEWED,
        evidence_source=EvidenceSource.LESSON_STEP,
        strength=EvidenceStrength.NONE,
        hint_level=HintLevel.NONE,
        attempt_count=0,
        independent=False,
        occurred_at=datetime.now(UTC),
        metadata={"step_type": step.step_type.value},
    )


def response_event(
    state: LearningSessionState,
    step: LessonStep,
    evaluation: StudentAnswerEvaluation,
    evidence: TopicEvidence | None = None,
    interaction_type: InteractionType | None = None,
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE,
    policy: PedagogyPolicy | None = None,
) -> EvidenceEventProposal:
    """One answered question, described rather than scored."""
    active = policy or get_policy()
    evidence_type = _EVIDENCE_TYPES.get(
        step.step_type, LearningEvidenceType.APPLICATION_RESPONSE
    )
    source_quality = evidence.source_quality if evidence else "high"

    # Activation is participation, not performance. Recording it as correct
    # would manufacture evidence from a question that was never marked.
    unmarked = evaluation.evaluator == "unmarked"
    strength = (
        EvidenceStrength.NONE
        if unmarked
        else active.evidence.strength_for(
            evidence_type,
            evaluation.correctness_state,
            interaction_type,
            evaluation.hint_level,
            source_quality,
        )
    )

    source = (
        EvidenceSource.LESSON_KNOWLEDGE_CHECK
        if step.step_type is StepType.KNOWLEDGE_CHECK
        else EvidenceSource.LESSON_INTERACTION
    )

    event = EvidenceEventProposal(
        student_uuid=state.student_uuid,
        course_uuid=state.course_uuid,
        topic_uuid=state.topic_uuid,
        session_uuid=state.session_uuid,
        step_uuid=step.uuid,
        evidence_type=(
            LearningEvidenceType.STEP_VIEWED if unmarked else evidence_type
        ),
        evidence_source=source,
        interaction_type=interaction_type,
        correctness=None if unmarked else evaluation.correctness_state,
        strength=strength,
        difficulty="low_stakes",
        hint_level=evaluation.hint_level,
        attempt_count=evaluation.attempt,
        independent=evaluation.is_independent and not unmarked,
        misconception_codes=[
            m.misconception_code for m in evaluation.misconceptions
        ],
        source_quality=source_quality,
        occurred_at=datetime.now(UTC),
        # Not evidence about the course. Provisional rather than dropped, because
        # the exchange still happened.
        validity=(
            "provisional"
            if provenance is ContentProvenance.SUPPLEMENTARY
            else "valid"
        ),
        metadata={"step_type": step.step_type.value},
    )

    logger.info(
        "tutor.evidence_event",
        session_uuid=str(state.session_uuid),
        evidence_type=event.evidence_type.value,
        strength=event.strength.value,
        hint_level=int(event.hint_level),
        independent=event.independent,
        attempt=event.attempt_count,
    )
    return event


def misconception_event(
    state: LearningSessionState,
    step: LessonStep,
    evaluation: StudentAnswerEvaluation,
    evidence: TopicEvidence | None = None,
) -> EvidenceEventProposal | None:
    """A specific confusion, observed once."""
    if not evaluation.misconceptions:
        return None

    observed = evaluation.misconceptions[0]
    return EvidenceEventProposal(
        student_uuid=state.student_uuid,
        course_uuid=state.course_uuid,
        topic_uuid=state.topic_uuid,
        session_uuid=state.session_uuid,
        step_uuid=step.uuid,
        evidence_type=LearningEvidenceType.MISCONCEPTION_OBSERVED,
        evidence_source=EvidenceSource.LESSON_INTERACTION,
        correctness=evaluation.correctness_state,
        # A gap worth acting on, not a measurement of what the student knows.
        strength=EvidenceStrength.WEAK,
        hint_level=evaluation.hint_level,
        attempt_count=evaluation.attempt,
        independent=False,
        misconception_codes=[observed.misconception_code],
        source_quality=evidence.source_quality if evidence else "high",
        occurred_at=datetime.now(UTC),
        metadata={
            "step_type": step.step_type.value,
            "confidence": f"{observed.confidence:.2f}",
        },
    )


def tutor_exchange_event(
    state: LearningSessionState,
    step_uuid: UUID | None,
    provenance: ContentProvenance,
) -> EvidenceEventProposal:
    """A student asked something."""
    return EvidenceEventProposal(
        student_uuid=state.student_uuid,
        course_uuid=state.course_uuid,
        topic_uuid=state.topic_uuid,
        session_uuid=state.session_uuid,
        step_uuid=step_uuid,
        evidence_type=LearningEvidenceType.STEP_VIEWED,
        evidence_source=EvidenceSource.TUTOR_EXCHANGE,
        strength=EvidenceStrength.NONE,
        occurred_at=datetime.now(UTC),
        validity=(
            "provisional"
            if provenance is ContentProvenance.SUPPLEMENTARY
            else "valid"
        ),
    )


def is_passive(step_type: StepType) -> bool:
    """Whether a step can produce nothing but a view event."""
    return step_type in _PASSIVE_STEPS


def summarise(events: list[EvidenceEventProposal]) -> dict[str, int]:
    """Counts for logging and metrics."""
    return {
        "events": len(events),
        "interactions": sum(1 for e in events if e.correctness is not None),
        "correct": sum(
            1 for e in events if e.correctness is CorrectnessState.CORRECT
        ),
        "independent": sum(1 for e in events if e.independent),
        "misconceptions": sum(1 for e in events if e.misconception_codes),
        "no_strength": sum(
            1 for e in events if e.strength is EvidenceStrength.NONE
        ),
    }
