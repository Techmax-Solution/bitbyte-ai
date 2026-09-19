"""Course map quality metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from app.course_intelligence.schemas import (
    CourseMapProposal,
    CoverageStatus,
    EvidenceType,
    ScopeStatus,
)
from app.course_intelligence.vocabulary import merge_key

logger = structlog.get_logger(__name__)


@dataclass
class CourseMapMetrics:
    """Measurements over one proposal."""

    topics: int = 0
    unsupported_topics: int = 0
    ai_inferred_topics: int = 0
    teachable_topics: int = 0
    scoped_topics: int = 0
    coverage_gaps: int = 0
    conflicts: int = 0
    duplicate_candidates: int = 0
    dependencies: int = 0
    inferred_dependencies: int = 0
    coverage_distribution: dict[str, int] = field(default_factory=dict)
    scope_distribution: dict[str, int] = field(default_factory=dict)
    unsupported_titles: list[str] = field(default_factory=list)

    @property
    def unsupported_topic_rate(self) -> float:
        """Topics whose title no cited source contains."""
        if not self.topics:
            return 0.0
        return round(self.unsupported_topics / self.topics, 4)

    @property
    def teachable_rate(self) -> float:
        """How much of the map a student could actually study today."""
        if not self.topics:
            return 0.0
        return round(self.teachable_topics / self.topics, 4)

    @property
    def ai_inferred_rate(self) -> float:
        if not self.topics:
            return 0.0
        return round(self.ai_inferred_topics / self.topics, 4)

    def as_dict(self) -> dict:
        return {
            "topics": self.topics,
            "unsupported_topic_rate": self.unsupported_topic_rate,
            "teachable_rate": self.teachable_rate,
            "ai_inferred_rate": self.ai_inferred_rate,
            "coverage_gaps": self.coverage_gaps,
            "conflicts": self.conflicts,
            "duplicate_candidates": self.duplicate_candidates,
            "dependencies": self.dependencies,
            "inferred_dependencies": self.inferred_dependencies,
            "coverage_distribution": self.coverage_distribution,
            "scope_distribution": self.scope_distribution,
        }


def _is_supported(title: str, proposal_topic) -> bool:
    """Whether a cited source actually contains the topic's title."""
    key = merge_key(title)
    if not key:
        return False

    for reference in proposal_topic.source_refs:
        haystack = f"{reference.excerpt} {reference.heading_path or ''}"
        if key in merge_key(haystack):
            return True
    return False


def measure_proposal(proposal: CourseMapProposal) -> CourseMapMetrics:
    """Measure one proposal, without judging whether the course is any good."""
    metrics = CourseMapMetrics(topics=len(proposal.topics))

    for topic in proposal.topics:
        coverage = topic.coverage.status.value
        scope = topic.scope_status.value
        metrics.coverage_distribution[coverage] = (
            metrics.coverage_distribution.get(coverage, 0) + 1
        )
        metrics.scope_distribution[scope] = metrics.scope_distribution.get(scope, 0) + 1

        if topic.is_ai_inferred:
            metrics.ai_inferred_topics += 1
        elif not _is_supported(topic.title, topic):
            # Only evidence-backed topics are held to the grounding invariant.
            # An inferred topic is labelled as such and judged on its own terms.
            metrics.unsupported_topics += 1
            metrics.unsupported_titles.append(topic.title)

        if topic.coverage.is_teachable:
            metrics.teachable_topics += 1
        if topic.scope_status is not ScopeStatus.UNKNOWN:
            metrics.scoped_topics += 1
        if topic.coverage.status is CoverageStatus.CONFLICTING:
            metrics.conflicts += 1
        if topic.duplicate_candidate_uuid is not None:
            metrics.duplicate_candidates += 1

    metrics.coverage_gaps = len(proposal.coverage_gaps)
    metrics.dependencies = len(proposal.dependencies)
    metrics.inferred_dependencies = sum(
        1 for d in proposal.dependencies if d.evidence_type is EvidenceType.INFERRED
    )

    logger.info(
        "course_map.measured",
        course_uuid=str(proposal.course_uuid),
        **metrics.as_dict(),
    )
    return metrics
