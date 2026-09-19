"""Turning three phases' evidence into one shape.

Phases 5, 6 and 7 all emit `EvidenceEventProposal`. They agree on the envelope
and differ in what they put in it: a lesson knows about hints and attempts, a
flashcard knows about elapsed hours and ratings, a quiz knows about partial
credit and question quality. Normalising means reading each phase's own fields
out of the places that phase puts them - and keeping them, in
`source_metadata`, rather than flattening them away.

**This is a read, not a second store.** Laravel holds the evidence records.
Phase 8 normalises what it is given, computes, and returns. Nothing here
persists anything, which is what keeps there being exactly one place where
learning evidence lives.

Two rules that matter more than the parsing.

**Deduplication is by `source_event_uuid`.** A quiz submission retried after a
dropped connection must not be counted twice, and the emitting phase's own
identifier is the only reliable guard. Counting a single answer twice would be
invisible and would inflate exactly the evidence a student is judged on.

**An observation with nothing to say is dropped, not scored zero.** A step that
was merely viewed, an unanswered question, an ungradable response - none of
these are failures. Turning them into zeros would manufacture evidence of not
knowing something out of somebody closing a tab.
"""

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

# Evidence types that describe activity rather than demonstrated understanding.
# Reading a step is how learning happens; it is not how learning is shown.
_PASSIVE_TYPES = frozenset({LearningEvidenceType.STEP_VIEWED})

# Flashcard ratings, as Phase 6 labels them, mapped to what they demonstrate.
# "Again" is a failed retrieval and real evidence of a gap. "Hard" is a success
# that cost something, which is not the same as a clean one.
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
    """What the response actually demonstrated.

    Phase 7 states it outright. Phases 5 and 6 do not, so it is read from the
    evidence type: predicting an output or explaining a mechanism is a different
    demonstration from recognising a definition, and the model is built on that
    difference.
    """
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
    """`provisional` is Phase 5's label for supplementary work.

    It is handled by the supplementary flag rather than by validity, because
    the evidence is not in doubt - it is simply about something other than the
    course.
    """
    raw = (event.validity or "valid").lower()
    if raw in {"disputed", "invalid"}:
        return EvidenceValidity(raw)
    return EvidenceValidity.VALID


def _quality_confidence(event: EvidenceEventProposal) -> QualityConfidence:
    raw = (event.quality_confidence or "").lower()
    if raw in {"high", "medium", "low"}:
        return QualityConfidence(raw)
    # Phases 5 and 6 have no question gate of their own. Medium is the honest
    # default: not vouched for, not suspect.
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
    """One event, in the shape the mastery arithmetic needs.

    Returns `None` for anything that demonstrates nothing: passive activity, an
    unanswered question, an ungradable response. That is not the same as a zero
    and must never be recorded as one.
    """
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
        # Nobody judged it. Recording it as evidence would make an observation
        # out of an absence.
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
    """Normalise a batch, dropping duplicates and anything uninformative.

    `already_applied` is the set of source event identifiers a caller has
    previously folded in. Passing it makes an incremental update safe against
    redelivery: Phase 7 retrying a submission, or Laravel replaying a queue,
    cannot inflate the evidence a student is judged on.

    Ordering is by `occurred_at`, so evidence that arrives late still lands in
    the right place. Events can reach this service out of order - a queue
    retries, a phone reconnects - and a model that trusted arrival order would
    give two students with identical histories different estimates.
    """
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
