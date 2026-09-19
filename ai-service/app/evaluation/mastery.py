"""Mastery quality metrics.

A mastery model cannot be checked by looking at its output. A student told they
are Secure has no way to know whether that rested on twelve varied unaided
successes or on one lucky click, and neither does anyone reading the number. So
the properties that make it trustworthy have to be measured rather than
inspected.

Four numbers matter most, and three of them are ones a model inclined to
flatter itself would leave uncomputed.

**`oscillation_rate`** is the share of recomputations that flipped a state back
to one it recently held. It is the metric for "does this feel arbitrary": a
student watching Developing to Secure to Developing across three answers learns
that the label means nothing. Hysteresis exists to keep this near zero, and
without measuring it nobody would notice hysteresis being tuned away.

**`spike_resistance`** asks what one additional answer can do. A single response
that moves a well-evidenced topic by more than a little means the model is
last-answer-wins wearing a weighted average, and months of evidence can be
undone by a bad morning.

**`not_enough_evidence_rate`** is the share of topics the model declines to
judge. A high value is not a failure. It is an accurate description of a course
nobody has been assessed on, and the correct response is to ask questions rather
than to lower the evidence floor until the number improves - which is exactly how
a product starts inventing confidence it has not earned.

**`confidence_calibration`** checks the two axes have not quietly merged.
Confidence is about the evidence and mastery is about the answers; if they
correlate perfectly, one of them has stopped doing its job.

No student answers and no question text are recorded here. Counts, rates and
enum names carry everything, and a metrics table is exactly where a private
answer ends up being kept for years by accident.
"""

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
        """Not a target to minimise.

        Lowering the evidence floor until this improves is how a product starts
        stating conclusions it has not earned.
        """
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
        """Share of changes that undid a recent change.

        The metric for "does this feel arbitrary".
        """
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
    """Measure a sequence of changes for one topic, in order.

    A reversal is a change back to the state held one change ago - Developing
    to Secure to Developing. That pattern is what hysteresis exists to prevent
    and what a student experiences as the system being unable to make up its
    mind.
    """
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
    """How far one additional answer moved a well-evidenced estimate.

    Returned as the absolute score movement. A large value on a topic with
    substantial history means the model is last-answer-wins wearing a weighted
    average, and months of evidence can be undone by a bad morning.
    """
    if before.internal_score is None or after.internal_score is None:
        return 0.0
    return round(abs(after.internal_score - before.internal_score), 6)


def confidence_calibration(
    snapshots: Sequence[TopicMasterySnapshot],
) -> dict:
    """Whether confidence and mastery are still separate things.

    They answer different questions - "how well does the evidence say they
    understand it" and "how much evidence is there" - and a model where they
    move together has quietly collapsed into one axis. The specific failure
    that matters is high confidence on thin evidence, so it is counted
    directly rather than inferred from a correlation.
    """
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
    """Why evidence was left out, by reason.

    An operational metric. Exclusions climbing means something changed upstream
    - questions being invalidated, sources degrading - and says so before a
    student notices their progress stopped moving.
    """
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
    """The product's central rule, as a boolean a test can assert.

    A topic whose evidence is entirely passive must never carry a state. Kept
    as a named check rather than living only inside a rate somebody has to
    remember to read.
    """
    return all(
        snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE
        for snapshot in snapshots
        if snapshot.evidence_summary.valid_events == 0
    )


def no_estimate_without_evidence(
    snapshots: Sequence[TopicMasterySnapshot],
) -> bool:
    """No topic may show a number it has not earned.

    The single most damaging thing this model could display is 0% for a topic
    nobody has been asked about, so it gets its own check.
    """
    return all(
        snapshot.display_score is None
        for snapshot in snapshots
        if snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE
    )


def aggregate(runs: Sequence[DistributionMetrics]) -> dict:
    """Roll several populations into one report.

    Rates are recomputed from the totals rather than averaged, because a mean
    of rates weights a student with two topics the same as one with twenty.
    """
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
