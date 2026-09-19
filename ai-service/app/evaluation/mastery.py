"""Mastery quality metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import structlog

from app.mastery.schemas import (
    Confidence,
    MasteryChangeEvent,
    MasteryState,
    TopicMasterySnapshot,
)

logger = structlog.get_logger(__name__)

_ORDER = {
    MasteryState.NOT_ENOUGH_EVIDENCE: 0,
    MasteryState.EMERGING: 1,
    MasteryState.DEVELOPING: 2,
    MasteryState.SECURE: 3,
    MasteryState.STRONG: 4,
}


@dataclass
class DistributionMetrics:
    """How a population of estimates is spread."""

    topics: int = 0
    state_distribution: dict[str, int] = field(default_factory=dict)
    confidence_distribution: dict[str, int] = field(default_factory=dict)
    scored_topics: int = 0
    unresolved_misconceptions: int = 0
    topics_with_excluded_evidence: int = 0

    @property
    def not_enough_evidence_rate(self) -> float:
        """Not a target to minimise."""
        if not self.topics:
            return 0.0
        missing = self.state_distribution.get(
            MasteryState.NOT_ENOUGH_EVIDENCE.value, 0
        )
        return round(missing / self.topics, 4)

    @property
    def high_confidence_rate(self) -> float:
        if not self.topics:
            return 0.0
        return round(
            self.confidence_distribution.get(Confidence.HIGH.value, 0)
            / self.topics,
            4,
        )

    def as_dict(self) -> dict:
        return {
            "topics": self.topics,
            "scored_topics": self.scored_topics,
            "not_enough_evidence_rate": self.not_enough_evidence_rate,
            "high_confidence_rate": self.high_confidence_rate,
            "unresolved_misconceptions": self.unresolved_misconceptions,
            "topics_with_excluded_evidence": self.topics_with_excluded_evidence,
            "state_distribution": dict(self.state_distribution),
            "confidence_distribution": dict(self.confidence_distribution),
        }


def measure_distribution(
    snapshots: Sequence[TopicMasterySnapshot],
) -> DistributionMetrics:
    """Measure a population of estimates."""
    metrics = DistributionMetrics(topics=len(snapshots))

    for snapshot in snapshots:
        state = snapshot.state.value
        confidence = snapshot.confidence.value
        metrics.state_distribution[state] = (
            metrics.state_distribution.get(state, 0) + 1
        )
        metrics.confidence_distribution[confidence] = (
            metrics.confidence_distribution.get(confidence, 0) + 1
        )
        if snapshot.internal_score is not None:
            metrics.scored_topics += 1
        metrics.unresolved_misconceptions += len(snapshot.unresolved_misconceptions)
        if any(item.excluded for item in snapshot.contributions):
            metrics.topics_with_excluded_evidence += 1

    logger.info("evaluation.mastery_distribution", **metrics.as_dict())
    return metrics


@dataclass
class StabilityMetrics:
    """Whether the model moves for reasons a student would recognise."""

    recomputations: int = 0
    state_changes: int = 0
    confidence_changes: int = 0
    reversals: int = 0
    upward_changes: int = 0
    downward_changes: int = 0
    largest_single_step: int = 0

    @property
    def oscillation_rate(self) -> float:
        """Share of changes that undid a recent change."""
        if not self.state_changes:
            return 0.0
        return round(self.reversals / self.state_changes, 4)

    @property
    def change_rate(self) -> float:
        if not self.recomputations:
            return 0.0
        return round(self.state_changes / self.recomputations, 4)

    def as_dict(self) -> dict:
        return {
            "recomputations": self.recomputations,
            "state_changes": self.state_changes,
            "confidence_changes": self.confidence_changes,
            "change_rate": self.change_rate,
            "oscillation_rate": self.oscillation_rate,
            "upward_changes": self.upward_changes,
            "downward_changes": self.downward_changes,
            "largest_single_step": self.largest_single_step,
        }


def measure_stability(changes: Sequence[MasteryChangeEvent]) -> StabilityMetrics:
    """Measure a sequence of changes for one topic, in order."""
    metrics = StabilityMetrics(recomputations=len(changes))
    history: list[MasteryState] = []

    for change in changes:
        if change.previous_state is not change.new_state:
            metrics.state_changes += 1
            step = abs(_ORDER[change.new_state] - _ORDER[change.previous_state])
            metrics.largest_single_step = max(metrics.largest_single_step, step)

            if _ORDER[change.new_state] > _ORDER[change.previous_state]:
                metrics.upward_changes += 1
            else:
                metrics.downward_changes += 1

            if len(history) >= 1 and history[-1] is change.new_state:
                metrics.reversals += 1
            history.append(change.previous_state)

        if change.previous_confidence is not change.new_confidence:
            metrics.confidence_changes += 1

    logger.info("evaluation.mastery_stability", **metrics.as_dict())
    return metrics


def spike_resistance(
    before: TopicMasterySnapshot, after: TopicMasterySnapshot
) -> float:
    """How far one additional answer moved a well-evidenced estimate."""
    if before.internal_score is None or after.internal_score is None:
        return 0.0
    return round(abs(after.internal_score - before.internal_score), 6)


def confidence_calibration(
    snapshots: Sequence[TopicMasterySnapshot],
) -> dict:
    """Whether confidence and mastery are still separate things."""
    scored = [s for s in snapshots if s.internal_score is not None]
    if not scored:
        return {
            "scored_topics": 0,
            "high_confidence_on_thin_evidence": 0,
            "low_confidence_on_rich_evidence": 0,
            "mean_events_by_confidence": {},
        }

    thin_but_confident = sum(
        1
        for s in scored
        if s.confidence is Confidence.HIGH and s.evidence_summary.valid_events < 5
    )
    rich_but_unsure = sum(
        1
        for s in scored
        if s.confidence is Confidence.LOW and s.evidence_summary.valid_events >= 8
    )

    by_confidence: dict[str, list[int]] = {}
    for snapshot in scored:
        by_confidence.setdefault(snapshot.confidence.value, []).append(
            snapshot.evidence_summary.valid_events
        )

    return {
        "scored_topics": len(scored),
        # Should be zero. High confidence is a claim about evidence volume.
        "high_confidence_on_thin_evidence": thin_but_confident,
        "low_confidence_on_rich_evidence": rich_but_unsure,
        "mean_events_by_confidence": {
            level: round(sum(counts) / len(counts), 2)
            for level, counts in sorted(by_confidence.items())
        },
    }


def evidence_exclusion_report(
    snapshots: Sequence[TopicMasterySnapshot],
) -> dict[str, int]:
    """Why evidence was left out, by reason."""
    counts: dict[str, int] = {}
    for snapshot in snapshots:
        for contribution in snapshot.contributions:
            if not contribution.excluded:
                continue
            reason = contribution.exclusion_reason or "unspecified"
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def no_passive_activity_became_mastery(
    snapshots: Sequence[TopicMasterySnapshot],
) -> bool:
    """The product's central rule, as a boolean a test can assert."""
    return all(
        snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE
        for snapshot in snapshots
        if snapshot.evidence_summary.valid_events == 0
    )


def no_estimate_without_evidence(
    snapshots: Sequence[TopicMasterySnapshot],
) -> bool:
    """No topic may show a number it has not earned."""
    return all(
        snapshot.display_score is None
        for snapshot in snapshots
        if snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE
    )


def aggregate(runs: Sequence[DistributionMetrics]) -> dict:
    """Roll several populations into one report."""
    total = DistributionMetrics()
    for run in runs:
        total.topics += run.topics
        total.scored_topics += run.scored_topics
        total.unresolved_misconceptions += run.unresolved_misconceptions
        total.topics_with_excluded_evidence += run.topics_with_excluded_evidence
        for source, target in (
            (run.state_distribution, total.state_distribution),
            (run.confidence_distribution, total.confidence_distribution),
        ):
            for key, count in source.items():
                target[key] = target.get(key, 0) + count
    return total.as_dict()
