"""Scope classification."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from uuid import UUID

import structlog

from app.core.enums import MaterialType
from app.course_intelligence.candidates import (
    TopicCandidate,
    TopicEvidence,
    TopicOrigin,
)
from app.course_intelligence.outline import ScopeItem
from app.course_intelligence.schemas import ConfirmedMap, ReviewFlag, ScopeStatus
from app.course_intelligence.vocabulary import match_key, merge_key

logger = structlog.get_logger(__name__)

# The course author speaking. The reservation is for imperfect parsing only.
CONFIRMED_CONFIDENCE = 0.95

# More than an undeclared topic, less than a declaration.
VARIANT_CONFIDENCE = 0.8

# Strong, though a lecturer may cover background the course never assesses.
PROBABLE_CONFIDENCE = 0.7

# Weaker than the current syllabus: papers age and courses change.
EXAMINED_CONFIDENCE = 0.6

# May be a course topic, may be something they read around the subject.
INFERRED_CONFIDENCE = 0.4

# Scope read off an unreliable heading may be read off a misrecognised word.
LOW_RELIABILITY_CAP = 0.5

_WEAK_RELIABILITY = frozenset({"low", "unusable"})

# They describe the course; they cannot stand in for teaching material.
_NON_TEACHING = frozenset({MaterialType.COURSE_OUTLINE, MaterialType.PAST_QUESTIONS})


@dataclass
class ScopeDecision:
    """Where a topic stands, and why it stands there."""

    status: ScopeStatus
    reason: str
    confidence: float = 0.0
    flags: list[ReviewFlag] = field(default_factory=list)
    near_outline_title: str | None = None

    @property
    def is_in_scope(self) -> bool:
        """Whether the topic belongs on a study plan at all."""
        return self.status in {
            ScopeStatus.CONFIRMED_SCOPE,
            ScopeStatus.PROBABLE_SCOPE,
            ScopeStatus.INFERRED_SCOPE,
        }


@dataclass
class ScopeContext:
    """What the course as a whole knows about its own boundaries."""

    outline_keys: set[str] = field(default_factory=set)
    outline_titles_by_match: dict[str, str] = field(default_factory=dict)
    student_material_uuids: set[UUID] = field(default_factory=set)
    excluded_keys: set[str] = field(default_factory=set)
    has_lecturer_material: bool = False

    @property
    def has_outline(self) -> bool:
        """Whether a syllabus was uploaded *and* parsed into topics."""
        return bool(self.outline_keys)

    @property
    def has_scope_anchor(self) -> bool:
        """Whether anything in the course can establish scope at all."""
        return self.has_outline or self.has_lecturer_material


def build_context(
    outline_items: list[ScopeItem],
    candidates: list[TopicCandidate] | None = None,
    confirmed_map: ConfirmedMap | None = None,
    student_material_uuids: set[UUID] | None = None,
) -> ScopeContext:
    """Gather the course-level facts every scope decision depends on."""
    student = set(student_material_uuids or ())
    context = ScopeContext(student_material_uuids=student)

    for item in outline_items:
        context.outline_keys.add(item.key)
        # First spelling wins, so a duplicate entry does not decide the outcome.
        context.outline_titles_by_match.setdefault(match_key(item.title), item.title)

    for candidate in candidates or ():
        for evidence in candidate.evidence:
            if (
                evidence.material_type not in _NON_TEACHING
                and evidence.material_uuid not in student
            ):
                context.has_lecturer_material = True

    if confirmed_map is not None:
        for topic in confirmed_map.topics:
            if not topic.excluded:
                continue
            # origin_key survives a rename; the title catches a student-added topic.
            if topic.origin_key:
                context.excluded_keys.add(topic.origin_key)
            context.excluded_keys.add(merge_key(topic.title))

    return context


def _partition_sources(
    candidate: TopicCandidate, context: ScopeContext
) -> tuple[list[TopicEvidence], list[TopicEvidence], list[TopicEvidence]]:
    """Split a candidate's evidence by the authority behind each source."""
    lecturer: list[TopicEvidence] = []
    student: list[TopicEvidence] = []
    examined: list[TopicEvidence] = []

    for evidence in candidate.evidence:
        if evidence.material_type is MaterialType.COURSE_OUTLINE:
            continue
        if evidence.material_type is MaterialType.PAST_QUESTIONS:
            examined.append(evidence)
        elif evidence.material_uuid in context.student_material_uuids:
            student.append(evidence)
        else:
            lecturer.append(evidence)

    return lecturer, student, examined


def _temper(candidate: TopicCandidate, decision: ScopeDecision) -> ScopeDecision:
    """Lower a decision resting entirely on badly extracted pages."""
    evidence = candidate.evidence
    if not evidence:
        return decision
    if any(e.reliability not in _WEAK_RELIABILITY for e in evidence):
        return decision

    decision.confidence = min(decision.confidence, LOW_RELIABILITY_CAP)
    if ReviewFlag.LOW_CONFIDENCE not in decision.flags:
        decision.flags.append(ReviewFlag.LOW_CONFIDENCE)
    return decision


def classify_scope(candidate: TopicCandidate, context: ScopeContext) -> ScopeDecision:
    """Decide whether one topic is part of the course, and on whose authority."""
    key = candidate.key

    # Anything else means quietly overruling the person the system works for.
    if key in context.excluded_keys:
        return ScopeDecision(
            status=ScopeStatus.NOT_IN_SCOPE,
            reason="excluded_by_student",
            confidence=1.0,
        )

    # Only a document can declare scope.
    if candidate.origin is TopicOrigin.GENERATED:
        return _temper(
            candidate,
            ScopeDecision(
                status=ScopeStatus.INFERRED_SCOPE,
                reason="grouped_by_the_system",
                confidence=INFERRED_CONFIDENCE,
                flags=[ReviewFlag.AI_INFERRED],
            ),
        )

    near = context.outline_titles_by_match.get(match_key(candidate.title))

    if candidate.declared_by_outline or key in context.outline_keys:
        return _temper(
            candidate,
            ScopeDecision(
                status=ScopeStatus.CONFIRMED_SCOPE,
                reason="declared_in_the_course_outline",
                confidence=CONFIRMED_CONFIDENCE,
            ),
        )

    lecturer, student, examined = _partition_sources(candidate, context)

    if lecturer:
        if near:
            # Worth more than an undeclared topic, still a separate entry.
            decision = ScopeDecision(
                status=ScopeStatus.PROBABLE_SCOPE,
                reason="taught_under_a_variant_of_a_declared_title",
                confidence=VARIANT_CONFIDENCE,
                flags=[ReviewFlag.POSSIBLE_DUPLICATE],
                near_outline_title=near,
            )
        else:
            decision = ScopeDecision(
                status=ScopeStatus.PROBABLE_SCOPE,
                reason=(
                    "taught_but_not_declared"
                    if context.has_outline
                    else "taught_in_course_material"
                ),
                confidence=PROBABLE_CONFIDENCE,
            )
        return _temper(candidate, decision)

    if examined:
        # Either the outline omitted it or the paper is old, and only the student knows.
        flags = [ReviewFlag.OUT_OF_SYLLABUS] if context.has_outline else []
        return _temper(
            candidate,
            ScopeDecision(
                status=ScopeStatus.PROBABLE_SCOPE,
                reason="examined_in_a_past_paper",
                confidence=EXAMINED_CONFIDENCE,
                flags=flags,
                near_outline_title=near,
            ),
        )

    if student:
        if not context.has_scope_anchor:
            return ScopeDecision(
                status=ScopeStatus.UNKNOWN,
                reason="no_scope_anchor_in_the_course",
                confidence=0.0,
                flags=[ReviewFlag.SPARSE_EVIDENCE],
            )
        return _temper(
            candidate,
            ScopeDecision(
                status=ScopeStatus.INFERRED_SCOPE,
                reason="only_in_your_own_uploads",
                confidence=INFERRED_CONFIDENCE,
                flags=[ReviewFlag.SPARSE_EVIDENCE],
                near_outline_title=near,
            ),
        )

    return ScopeDecision(
        status=ScopeStatus.UNKNOWN,
        reason="no_usable_evidence",
        confidence=0.0,
    )


def classify_all(
    candidates: list[TopicCandidate], context: ScopeContext
) -> dict[str, ScopeDecision]:
    """Classify every candidate, keyed by the same merge key they carry."""
    decisions = {c.key: classify_scope(c, context) for c in candidates}

    logger.info(
        "scope.classified",
        topics=len(decisions),
        has_outline=context.has_outline,
        has_scope_anchor=context.has_scope_anchor,
        distribution=dict(Counter(d.status.value for d in decisions.values())),
    )
    return decisions
