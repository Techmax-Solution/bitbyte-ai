"""Turning three phases' evidence into one shape."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from uuid import UUID

import structlog

from app.assessments.schemas import (
    Difficulty,
    EvidenceValidity,
    QualityConfidence,
    SkillType,
)
from app.mastery.schemas import LearningEvidence
from app.tutor.schemas import (
    ContentProvenance,
    CorrectnessState,
    EvidenceEventProposal,
    EvidenceSource,
    HintLevel,
    LearningEvidenceType,
)

logger = structlog.get_logger(__name__)

# Reading a step is how learning happens, not how it is shown.
_PASSIVE_TYPES = frozenset({LearningEvidenceType.STEP_VIEWED})

# "Again" is a failed retrieval; "Hard" is a success that cost something.
_RATING_CORRECTNESS: dict[str, CorrectnessState] = {
    "again": CorrectnessState.INCORRECT,
    "hard": CorrectnessState.PARTIALLY_CORRECT,
    "good": CorrectnessState.CORRECT,
    "easy": CorrectnessState.CORRECT,
}


def _float(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _skill_type(event: EvidenceEventProposal) -> SkillType:
    """What the response actually demonstrated."""
    if event.skill_type:
        try:
            return SkillType(event.skill_type)
        except ValueError:
            pass

    return {
        LearningEvidenceType.APPLICATION_RESPONSE: SkillType.APPLICATION,
        LearningEvidenceType.PREDICTION_RESPONSE: SkillType.APPLICATION,
        LearningEvidenceType.EXPLANATION_RESPONSE: SkillType.UNDERSTANDING,
        LearningEvidenceType.RECALL_RESPONSE: SkillType.RECALL,
        LearningEvidenceType.FLASHCARD_REVIEW: SkillType.RECALL,
        LearningEvidenceType.KNOWLEDGE_CHECK: SkillType.UNDERSTANDING,
    }.get(event.evidence_type, SkillType.RECALL)


def _difficulty(event: EvidenceEventProposal) -> Difficulty:
    """Phase 7 names a band; Phase 5 uses stakes language for the same idea."""
    raw = (event.difficulty or "").lower()
    if raw in {"easy", "medium", "hard"}:
        return Difficulty(raw)
    return {
        "low_stakes": Difficulty.EASY,
        "standard": Difficulty.MEDIUM,
        "stretch": Difficulty.HARD,
    }.get(raw, Difficulty.MEDIUM)


def _validity(event: EvidenceEventProposal) -> EvidenceValidity:
    """`provisional` is Phase 5's label for supplementary work."""
    raw = (event.validity or "valid").lower()
    if raw in {"disputed", "invalid"}:
        return EvidenceValidity(raw)
    return EvidenceValidity.VALID


def _quality_confidence(event: EvidenceEventProposal) -> QualityConfidence:
    raw = (event.quality_confidence or "").lower()
    if raw in {"high", "medium", "low"}:
        return QualityConfidence(raw)
    # Medium is honest for phases with no question gate: neither vouched nor suspect.
    return QualityConfidence.MEDIUM


def _flashcard_fields(
    event: EvidenceEventProposal,
) -> tuple[CorrectnessState, float | None, bool, str]:
    """Read a review's rating, spacing and card type out of its metadata."""
    meta = event.metadata
    rating = (meta.get("rating") or "").lower()
    correctness = _RATING_CORRECTNESS.get(rating, event.correctness)
    elapsed = _float(meta.get("elapsed_hours"))
    same_session = (meta.get("same_session_repeat") or "").lower() == "true"
    card_type = meta.get("card_type", "")
    settled = correctness or CorrectnessState.NOT_ANSWERED
    return settled, elapsed, same_session, card_type


def normalize(event: EvidenceEventProposal) -> LearningEvidence | None:
    """One event, in the shape the mastery arithmetic needs."""
    if event.evidence_type in _PASSIVE_TYPES:
        return None

    correctness = event.correctness or CorrectnessState.NOT_ANSWERED
    retrieval_delay: float | None = None
    same_session = False
    question_type = event.interaction_type.value if event.interaction_type else ""

    if event.evidence_source is EvidenceSource.FLASHCARD_REVIEW:
        correctness, retrieval_delay, same_session, card_type = _flashcard_fields(
            event
        )
        question_type = card_type or "flashcard"
    else:
        retrieval_delay = _float(event.metadata.get("elapsed_hours"))
        same_session = (
            event.metadata.get("same_session_repeat", "").lower() == "true"
        )
        question_type = question_type or event.metadata.get("question_type", "")

    if correctness in {CorrectnessState.NOT_ANSWERED, CorrectnessState.UNCLEAR}:
        # Nobody judged it; recording it would make an observation out of an absence.
        return None

    return LearningEvidence(
        source_event_uuid=event.uuid,
        student_uuid=event.student_uuid,
        course_uuid=event.course_uuid,
        topic_uuid=event.topic_uuid,
        subskill=event.metadata.get("subskill", ""),
        evidence_type=event.evidence_type,
        evidence_source=event.evidence_source,
        skill_type=_skill_type(event),
        question_type=question_type,
        difficulty=_difficulty(event),
        correctness=correctness,
        score=event.score,
        max_score=event.max_score,
        hint_level=event.hint_level or HintLevel.NONE,
        attempt_number=max(1, event.attempt_count or 1),
        misconception_codes=list(event.misconception_codes),
        retrieval_delay_hours=retrieval_delay,
        same_session_repeat=same_session,
        source_quality=event.source_quality or "unknown",
        question_quality=_quality_confidence(event),
        validity=_validity(event),
        is_supplementary=(
            (event.validity or "").lower() == "provisional"
            or event.metadata.get("provenance")
            == ContentProvenance.SUPPLEMENTARY.value
        ),
        occurred_at=event.occurred_at or datetime.now(UTC),
        source_metadata=dict(event.metadata),
    )


def normalize_all(
    events: Iterable[EvidenceEventProposal],
    already_applied: Iterable[UUID] | None = None,
) -> list[LearningEvidence]:
    """Normalise a batch, dropping duplicates and anything uninformative."""
    seen: set[UUID] = set(already_applied or [])
    normalised: list[LearningEvidence] = []
    duplicates = 0
    uninformative = 0

    for event in events:
        if event.uuid in seen:
            duplicates += 1
            continue
        seen.add(event.uuid)

        evidence = normalize(event)
        if evidence is None:
            uninformative += 1
            continue
        normalised.append(evidence)

    normalised.sort(key=lambda item: item.occurred_at)

    if duplicates or uninformative:
        logger.info(
            "mastery.evidence_normalized",
            accepted=len(normalised),
            duplicates_ignored=duplicates,
            uninformative_ignored=uninformative,
        )
    return normalised


def applied_uuids(evidence: Iterable[LearningEvidence]) -> list[UUID]:
    """The source identifiers behind a snapshot, for the next incremental run."""
    return [item.source_event_uuid for item in evidence]
