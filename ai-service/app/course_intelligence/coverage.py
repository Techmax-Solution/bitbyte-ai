"""Coverage assessment."""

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

# Four of six is rounded: something defined, explained, shown and compared.
STRONG_DEPTH = 4

# One lecturer four ways is thorough; two sources agreeing is corroborated.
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
    """Split retrieved material into scope evidence and teaching evidence."""
    scope = [r for r in results if _is_scope_evidence(r)]
    teaching = [r for r in results if not _is_scope_evidence(r)]
    return scope, teaching


def _is_strong(signals: TeachingSignals) -> bool:
    """Whether a topic is taught from several angles and corroborated."""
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
    """Judge how well the uploaded material teaches one topic."""
    scope_results, teaching_results = partition_evidence(results)

    # Neighbour pages are evidence about a different topic, not weak evidence
    # about this one. Letting them through turns "not covered" into "mentioned".
    teaching_results = relevant_results(topic, teaching_results)

    # Declared by a syllabus it is an actionable gap; otherwise simply absent.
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

    # Surfaced, never reconciled: picking a winner manufactures certainty.
    # Detected directly, because a conflict is a property of the sources.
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

    # A lesson built on it would present OCR guesswork as course content.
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

    # Volume is irrelevant: fifty passing references are still no explanation.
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

    # Defined without being shown, or shown without being defined.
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
    """Retrieve evidence for a topic and assess it."""
    from app.retrieval.search import SearchFilters, search

    results = search(session, topic, SearchFilters(course_uuid=course_uuid), top_k)
    return assess_coverage(topic, results)
