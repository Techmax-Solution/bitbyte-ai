"""Coverage assessment.

Answers the question a study plan depends on: **can this topic be learned from
what the student uploaded?**

That is not the same as "is this topic on the course". A syllabus proves scope.
Only teaching material proves coverage. The two are computed from different
evidence here, and a syllabus is explicitly excluded from counting toward
coverage, because otherwise every listed topic would look covered the moment it
was listed.

Phase 2's `resolve()` is reused, but its verdict is refined rather than mapped
straight across. It is tuned for answering questions and requires 25 words
before it will call something an explanation. That is right for a student
asking something and wrong for probing a topic: "Multiplication is repeated
addition. 4 x 3 = 4 + 4 + 4 = 12." is eleven words and teaches the topic. So
`resolve()` supplies conflict and reliability judgements, and teaching signals
supply the depth judgement.
"""

from __future__ import annotations

import structlog

from app.course_intelligence.schemas import (
    CoverageAssessment,
    CoverageStatus,
    ScopeStatus,
    SourceReference,
)
from app.course_intelligence.signals import (
    TeachingSignals,
    detect_signals,
    relevant_results,
)
from app.retrieval.evidence import (
    SupportStatus,
    _detect_conflicts,
    _is_scope_evidence,
    resolve,
)
from app.retrieval.search import SearchResult

logger = structlog.get_logger(__name__)

# How many distinct kinds of teaching a topic needs before it counts as taught
# from several angles rather than one. Four of six is a genuinely rounded
# treatment: something defined, explained, shown and compared.
STRONG_DEPTH = 4

# Materials that must independently cover a topic for it to be `strong`. One
# lecturer saying something four ways is thorough; two sources agreeing is
# corroborated.
STRONG_MATERIALS = 2


def _reference(result: SearchResult) -> SourceReference:
    excerpt = " ".join(result.text.split())
    return SourceReference(
        material_uuid=result.material_uuid,
        source_unit_uuids=list(result.source_unit_uuids),
        locator=result.citation(),
        heading_path=result.heading_path or result.heading,
        material_type=result.material_type,
        reliability=result.reliability,
        excerpt=excerpt[:237] + "..." if len(excerpt) > 240 else excerpt,
    )


def partition_evidence(
    results: list[SearchResult],
) -> tuple[list[SearchResult], list[SearchResult]]:
    """Split retrieved material into scope evidence and teaching evidence.

    A syllabus entry is proof the topic belongs to the course and proof of
    nothing else. Letting it count toward coverage would mark every declared
    topic as covered the instant it was declared, which is precisely the
    confusion this phase exists to prevent.
    """
    scope = [r for r in results if _is_scope_evidence(r)]
    teaching = [r for r in results if not _is_scope_evidence(r)]
    return scope, teaching


def _is_strong(signals: TeachingSignals) -> bool:
    """Whether a topic is taught from several angles and corroborated.

    Deliberately not a word count. Breadth of *kinds* plus more than one source
    is what distinguishes thorough treatment from a single long passage.
    """
    return (
        signals.is_teachable
        and signals.depth >= STRONG_DEPTH
        and len(signals.materials) >= STRONG_MATERIALS
    )


def assess_coverage(
    topic: str,
    results: list[SearchResult],
    scope_status: ScopeStatus = ScopeStatus.UNKNOWN,
) -> CoverageAssessment:
    """Judge how well the uploaded material teaches one topic.

    Takes already-retrieved results rather than a database session, so the
    decision is a pure function that can be tested without infrastructure.
    """
    scope_results, teaching_results = partition_evidence(results)

    # Retrieval ranks by similarity, so a query for one topic returns pages
    # about its neighbours. Those pages are not weak evidence about this topic,
    # they are evidence about a different one, and letting them through turns
    # "your materials do not cover this" into "your materials mention this".
    teaching_results = relevant_results(topic, teaching_results)

    # Nothing teaches this. When a syllabus declares it, that is a coverage gap
    # the student can act on; otherwise the topic is simply absent.
    if not teaching_results:
        in_scope = scope_status is ScopeStatus.CONFIRMED_SCOPE or bool(scope_results)
        return CoverageAssessment(
            status=CoverageStatus.MISSING,
            confidence=0.0,
            supporting_refs=[_reference(r) for r in scope_results[:3]],
            missing_aspects=[topic],
            explanation=(
                "Your course outline lists this topic, but none of the uploaded "
                "materials teach it."
                if in_scope
                else "The uploaded materials do not cover this topic."
            ),
        )

    assessment = resolve(topic, teaching_results)
    signals = detect_signals(topic, teaching_results)
    supporting = [_reference(r) for r in teaching_results[:5]]

    # Sources that disagree are surfaced, never reconciled. Picking a winner
    # would manufacture a certainty the material does not have.
    #
    # Conflicts are detected directly rather than read off `resolve()`, because
    # a conflict is a property of the sources rather than of the question asked.
    # `resolve()` short-circuits to "topic absent" when the query terms happen
    # not to appear, which would hide a contradiction sitting in the evidence.
    conflicting = _detect_conflicts(teaching_results)
    if conflicting or assessment.support_status is SupportStatus.CONFLICTING:
        return CoverageAssessment(
            status=CoverageStatus.CONFLICTING,
            confidence=min(assessment.confidence, 0.4),
            supporting_refs=supporting,
            conflicting_refs=[
                _reference(r) for r in (conflicting or assessment.conflicting)
            ],
            explanation="The uploaded sources disagree about this topic.",
        )

    # Everything teaching this topic was read badly. Building a lesson on it
    # would present OCR guesswork as course content.
    if assessment.support_status is SupportStatus.LOW_CONFIDENCE:
        return CoverageAssessment(
            status=CoverageStatus.LOW_CONFIDENCE,
            confidence=0.2,
            supporting_refs=supporting,
            explanation=(
                "Material on this topic exists, but the relevant pages were not "
                "extracted reliably enough to learn from."
            ),
        )

    covered = sorted(kind.value for kind in signals.kinds)

    # The topic is named but never developed: a title, an agenda line, a bullet
    # in a list. Volume is irrelevant here - fifty passing references are still
    # no explanation.
    if signals.depth == 0:
        return CoverageAssessment(
            status=CoverageStatus.MENTION_ONLY,
            confidence=0.3,
            supporting_refs=supporting,
            missing_aspects=["explanation", "example"],
            explanation=(
                "This topic is named in your materials, but they do not explain "
                "it."
            ),
        )

    # Something is taught, but not enough to learn from: defined without ever
    # being shown, or demonstrated without ever being defined.
    if not signals.is_teachable:
        missing = (
            ["worked example"] if signals.is_explained else ["definition"]
        )
        return CoverageAssessment(
            status=CoverageStatus.LIMITED,
            confidence=0.5,
            supporting_refs=supporting,
            covered_aspects=covered,
            missing_aspects=missing,
            explanation=(
                "Your materials introduce this topic but do not cover it fully."
            ),
        )

    status = (
        CoverageStatus.STRONG if _is_strong(signals) else CoverageStatus.ADEQUATE
    )
    confidence = min(1.0, 0.5 + 0.1 * signals.depth)

    return CoverageAssessment(
        status=status,
        confidence=round(confidence, 2),
        supporting_refs=supporting,
        covered_aspects=covered,
        missing_aspects=(
            ["content in images that could not be read"]
            if signals.has_unread_visual
            else []
        ),
        explanation=(
            "Your materials teach this topic from several angles."
            if status is CoverageStatus.STRONG
            else "Your materials cover this topic."
        ),
    )


def assess_topic_coverage(
    session,
    course_uuid,
    topic: str,
    top_k: int = 8,
) -> CoverageAssessment:
    """Retrieve evidence for a topic and assess it.

    The thin database-facing wrapper. All judgement lives in `assess_coverage`
    so it stays testable without infrastructure.
    """
    from app.retrieval.search import SearchFilters, search

    results = search(session, topic, SearchFilters(course_uuid=course_uuid), top_k)
    return assess_coverage(topic, results)
