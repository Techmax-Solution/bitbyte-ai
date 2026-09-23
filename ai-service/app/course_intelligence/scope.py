"""Scope classification.

Answers "is this topic part of the course?", which is a different question from
"can it be learned from the uploaded material?". Coverage answers the second one
and lives next door in `coverage.py`. Keeping them apart is the point of the
whole phase: a syllabus listing Multiplication settles scope and settles nothing
about coverage, and collapsing the two is how a study plan sends a student to
revise a topic their materials never teach.

Scope is a claim about authority, so it is decided by *who said so* rather than
by how much was said:

    the syllabus declares it             confirmed_scope
    the lecturer taught it               probable_scope
    only the student's own notes name it inferred_scope
    the student removed it               not_in_scope
    nothing in the course anchors it     unknown

The student's decision sits above every kind of evidence. An excluded topic
stays excluded no matter how much new material arrives, because the alternative
is a system that quietly overrules the person it is working for.

Nothing here is ever upgraded on a fuzzy match. "Normalisation" in the syllabus
and "Normalization" on a slide are recorded as a likely pair and left as two
topics, since merging them would silently pick one spelling and discard the
other.
"""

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

# A syllabus is the course author speaking, so it is nearly certain. The small
# reservation left is for a syllabus that parsed imperfectly, not for doubt
# about its authority.
CONFIRMED_CONFIDENCE = 0.95

# The lecturer taught it under a title the syllabus spells differently. More
# than an undeclared topic, less than a declaration.
VARIANT_CONFIDENCE = 0.8

# The lecturer built a heading around it. Strong evidence of a real course
# topic, though a lecturer may also cover background the course never assesses.
PROBABLE_CONFIDENCE = 0.7

# It was examined once. Good evidence, weaker than the current syllabus because
# papers age and courses change.
EXAMINED_CONFIDENCE = 0.6

# Only the student's own uploads name it. It may be a course topic; it may be
# something they read around the subject.
INFERRED_CONFIDENCE = 0.4

# Ceiling for a decision resting entirely on badly extracted pages. Scope read
# off an unreliable heading may be scope read off a misrecognised word.
LOW_RELIABILITY_CAP = 0.5

_WEAK_RELIABILITY = frozenset({"low", "unusable"})

# Material types that describe the course rather than teach it, and so cannot
# stand in for a lecturer's own teaching material.
_NON_TEACHING = frozenset({MaterialType.COURSE_OUTLINE, MaterialType.PAST_QUESTIONS})


@dataclass
class ScopeDecision:
    """Where a topic stands, and why it stands there.

    `reason` is kept separate from `status` so a decision can be explained
    without being re-derived. Two topics can both be `probable_scope` because a
    lecturer taught them, and only one of them because the syllabus never
    mentions it.
    """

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
    """What the course as a whole knows about its own boundaries.

    Built once per proposal, because scope is a course-level judgement: whether
    a heading counts as evidence depends on what else the course contains.
    """

    outline_keys: set[str] = field(default_factory=set)
    outline_titles_by_match: dict[str, str] = field(default_factory=dict)
    student_material_uuids: set[UUID] = field(default_factory=set)
    excluded_keys: set[str] = field(default_factory=set)
    has_lecturer_material: bool = False

    @property
    def has_outline(self) -> bool:
        """Whether a syllabus was uploaded *and* parsed into topics.

        An outline that yielded nothing is not an outline for this purpose. It
        is usually a two-column PDF that extracted badly, and treating it as a
        complete declaration of scope would mark every real topic as undeclared.
        """
        return bool(self.outline_keys)

    @property
    def has_scope_anchor(self) -> bool:
        """Whether anything in the course can establish scope at all.

        A course holding nothing but the student's own notes has no authority to
        appeal to. Topics there are `unknown` rather than `inferred`, because an
        inference has to be drawn from something.
        """
        return self.has_outline or self.has_lecturer_material


def build_context(
    outline_items: list[ScopeItem],
    candidates: list[TopicCandidate] | None = None,
    confirmed_map: ConfirmedMap | None = None,
    student_material_uuids: set[UUID] | None = None,
) -> ScopeContext:
    """Gather the course-level facts every scope decision depends on.

    `student_material_uuids` must come from Laravel, which knows who uploaded
    what. Unmarked material is treated as the lecturer's, matching the ordinary
    case where a student uploads their lecturer's slides. When Laravel sends
    nothing, personal notes read as course material, so the set is a real
    contract item rather than an optimisation.
    """
    student = set(student_material_uuids or ())
    context = ScopeContext(student_material_uuids=student)

    for item in outline_items:
        context.outline_keys.add(item.key)
        # First spelling wins, so a syllabus that lists a topic twice does not
        # depend on which entry happened to be parsed last.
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
            # Both keys are recorded: `origin_key` survives a rename, and the
            # title catches a topic the student added themselves, which never
            # had an origin key to begin with.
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
    """Lower a decision resting entirely on badly extracted pages.

    The status is left alone: a syllabus is still a syllabus even if it scanned
    poorly. Only the confidence moves, because the word the decision was read
    from may not be the word on the page.
    """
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

    # The student's own decision outranks every kind of evidence, including new
    # material arriving under the original title. Anything else would mean the
    # system quietly overruling the person it works for.
    if key in context.excluded_keys:
        return ScopeDecision(
            status=ScopeStatus.NOT_IN_SCOPE,
            reason="excluded_by_student",
            confidence=1.0,
        )

    # A topic the system grouped for itself can never rise above inferred, no
    # matter what it was grouped from. Only a document can declare scope.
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
            # Almost certainly the declared topic under another spelling. Worth
            # more confidence than an undeclared topic, and still two separate
            # entries until the student says otherwise.
            decision = ScopeDecision(
                status=ScopeStatus.PROBABLE_SCOPE,
                reason="taught_under_a_variant_of_a_declared_title",
                confidence=VARIANT_CONFIDENCE,
                flags=[ReviewFlag.POSSIBLE_DUPLICATE],
                near_outline_title=near,
            )
        else:
            if context.has_outline:
                # Syllabus is curriculum authority: undeclared lecture headings
                # are teaching evidence for coverage, not new CourseTopics.
                decision = ScopeDecision(
                    status=ScopeStatus.NOT_IN_SCOPE,
                    reason="undeclared_when_outline_authoritative",
                    confidence=0.0,
                )
            else:
                decision = ScopeDecision(
                    status=ScopeStatus.PROBABLE_SCOPE,
                    reason="taught_in_course_material",
                    confidence=PROBABLE_CONFIDENCE,
                )
        return _temper(candidate, decision)

    if examined:
        # Examined but absent from the syllabus is genuinely useful to know: it
        # is either a topic the outline omitted or a paper from an older version
        # of the course, and only the student can tell which.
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
