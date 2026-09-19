"""Exam preparation quality metrics.

Readiness is the hardest number in this product to check by looking at it. A
student told they are Moderate has no way to know whether that rested on a
thoroughly assessed course or on half a course assessed twice, and neither does
anyone reading the figure. So the properties that make it trustworthy are
measured rather than inspected.

Four numbers matter most.

**`fabricated_readiness_count`** is the number of estimates that produced a
percentage without the evidence to support one. It must be zero. A readiness
figure over a course nobody has been assessed on is the most misleading thing
this phase could output, and it would look exactly like a good one.

**`mock_scope_shortfall_rate`** is the share of mocks covering less than the full
confirmed course. A high value is not a failure - it accurately describes a
course whose material is thin - and the correct response is more material, not a
lower coverage threshold.

**`blocked_topic_rate`** is the share of confirmed topics no material teaches.
This is the number that tells a course team which courses need uploads rather
than which need a better generator.

**`readiness_oscillation_rate`** is the share of recomputations that flipped a
state back to one recently held. Hysteresis exists to keep it near zero, and
tuning hysteresis away would not otherwise be noticed until students complained
the label was meaningless.

No student answers and no question text are recorded here. Counts, rates and
enum names carry everything.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import structlog

from app.revision.schemas import (
    ExamReadinessSnapshot,
    MockExamBlueprint,
    MockMode,
    MockResult,
    ReadinessState,
    RevisionPolicy,
    RevisionStage,
)

logger = structlog.get_logger(__name__)

_ORDER = {
    ReadinessState.NOT_ENOUGH_EVIDENCE: 0,
    ReadinessState.LIMITED: 1,
    ReadinessState.DEVELOPING: 2,
    ReadinessState.MODERATE: 3,
    ReadinessState.STRONG: 4,
}


@dataclass
class ReadinessMetrics:
    """How a population of readiness estimates is spread."""

    courses: int = 0
    state_distribution: dict[str, int] = field(default_factory=dict)
    confidence_distribution: dict[str, int] = field(default_factory=dict)
    scored_courses: int = 0
    fabricated_readiness_count: int = 0
    courses_with_missing_evidence: int = 0
    total_missing_evidence: int = 0
    high_risk_topics: int = 0

    @property
    def not_enough_evidence_rate(self) -> float:
        """Not a target to minimise.

        Lowering the evidence floor until this improves is how a product starts
        stating conclusions it has not earned.
        """
        if not self.courses:
            return 0.0
        missing = self.state_distribution.get(
            ReadinessState.NOT_ENOUGH_EVIDENCE.value, 0
        )
        return round(missing / self.courses, 4)

    @property
    def high_confidence_rate(self) -> float:
        if not self.courses:
            return 0.0
        return round(self.confidence_distribution.get("high", 0) / self.courses, 4)

    def as_dict(self) -> dict:
        return {
            "courses": self.courses,
            "scored_courses": self.scored_courses,
            "not_enough_evidence_rate": self.not_enough_evidence_rate,
            "high_confidence_rate": self.high_confidence_rate,
            "fabricated_readiness_count": self.fabricated_readiness_count,
            "courses_with_missing_evidence": self.courses_with_missing_evidence,
            "total_missing_evidence": self.total_missing_evidence,
            "high_risk_topics": self.high_risk_topics,
            "state_distribution": dict(self.state_distribution),
            "confidence_distribution": dict(self.confidence_distribution),
        }


def measure_readiness(
    snapshots: Sequence[ExamReadinessSnapshot],
) -> ReadinessMetrics:
    """Measure a population of readiness estimates."""
    metrics = ReadinessMetrics(courses=len(snapshots))

    for snapshot in snapshots:
        state = snapshot.state.value
        metrics.state_distribution[state] = (
            metrics.state_distribution.get(state, 0) + 1
        )
        confidence = snapshot.confidence.value
        metrics.confidence_distribution[confidence] = (
            metrics.confidence_distribution.get(confidence, 0) + 1
        )

        if snapshot.display_score is not None:
            metrics.scored_courses += 1
            # A number where the evidence does not support one. Must be zero.
            if snapshot.state is ReadinessState.NOT_ENOUGH_EVIDENCE:
                metrics.fabricated_readiness_count += 1

        if snapshot.missing_evidence:
            metrics.courses_with_missing_evidence += 1
            metrics.total_missing_evidence += len(snapshot.missing_evidence)
        metrics.high_risk_topics += len(snapshot.high_risk_topics)

    logger.info("evaluation.readiness_distribution", **metrics.as_dict())
    return metrics


@dataclass
class MockMetrics:
    """What the mock pipeline is producing."""

    requested: int = 0
    eligible: int = 0
    blocked: int = 0
    reduced_scope: int = 0
    blueprint_problems: int = 0
    completed: int = 0
    mode_distribution: dict[str, int] = field(default_factory=dict)
    total_scope_coverage: float = 0.0
    invalidated_questions: int = 0

    @property
    def eligibility_rate(self) -> float:
        if not self.requested:
            return 0.0
        return round(self.eligible / self.requested, 4)

    @property
    def mock_scope_shortfall_rate(self) -> float:
        """Share of mocks covering less than the whole confirmed course.

        Describes the material, not the generator. The response is more
        material, not a lower coverage threshold.
        """
        if not self.eligible:
            return 0.0
        return round(self.reduced_scope / self.eligible, 4)

    @property
    def mean_scope_coverage(self) -> float:
        if not self.eligible:
            return 0.0
        return round(self.total_scope_coverage / self.eligible, 4)

    def as_dict(self) -> dict:
        return {
            "requested": self.requested,
            "eligible": self.eligible,
            "blocked": self.blocked,
            "eligibility_rate": self.eligibility_rate,
            "reduced_scope": self.reduced_scope,
            "mock_scope_shortfall_rate": self.mock_scope_shortfall_rate,
            "mean_scope_coverage": self.mean_scope_coverage,
            "blueprint_problems": self.blueprint_problems,
            "completed": self.completed,
            "invalidated_questions": self.invalidated_questions,
            "mode_distribution": dict(self.mode_distribution),
        }


def measure_mocks(
    blueprints: Sequence[MockExamBlueprint | None],
    results: Sequence[MockResult] = (),
    problems_by_blueprint: Sequence[int] = (),
) -> MockMetrics:
    """Measure a run of mock generations and completions."""
    metrics = MockMetrics(requested=len(blueprints))

    for built in blueprints:
        if built is None:
            metrics.blocked += 1
            continue
        metrics.eligible += 1
        metrics.total_scope_coverage += built.scope_coverage
        if built.reduced_scope:
            metrics.reduced_scope += 1

    metrics.blueprint_problems = sum(problems_by_blueprint)

    for result in results:
        metrics.completed += 1
        mode = result.mode.value
        metrics.mode_distribution[mode] = metrics.mode_distribution.get(mode, 0) + 1
        metrics.invalidated_questions += result.invalidated_question_count

    logger.info("evaluation.mock_pipeline", **metrics.as_dict())
    return metrics


@dataclass
class RevisionMetrics:
    """What revision mode is asking for."""

    courses: int = 0
    stage_distribution: dict[str, int] = field(default_factory=dict)
    signal_distribution: dict[str, int] = field(default_factory=dict)
    blocked_topics: int = 0
    total_topics: int = 0
    capacity_shortfalls: int = 0

    @property
    def blocked_topic_rate(self) -> float:
        """Which courses need uploads rather than a better generator."""
        if not self.total_topics:
            return 0.0
        return round(self.blocked_topics / self.total_topics, 4)

    def as_dict(self) -> dict:
        return {
            "courses": self.courses,
            "blocked_topics": self.blocked_topics,
            "blocked_topic_rate": self.blocked_topic_rate,
            "capacity_shortfalls": self.capacity_shortfalls,
            "stage_distribution": dict(self.stage_distribution),
            "signal_distribution": dict(self.signal_distribution),
        }


def measure_revision(
    policies: Sequence[RevisionPolicy], topic_counts: Sequence[int] = ()
) -> RevisionMetrics:
    """Measure what preparation is being suggested across a population."""
    metrics = RevisionMetrics(courses=len(policies))

    for index, policy in enumerate(policies):
        stage = policy.stage.value
        metrics.stage_distribution[stage] = (
            metrics.stage_distribution.get(stage, 0) + 1
        )
        for signal in policy.signals:
            name = signal.signal_type.value
            metrics.signal_distribution[name] = (
                metrics.signal_distribution.get(name, 0) + 1
            )
        metrics.blocked_topics += len(policy.coverage_blocks)
        metrics.total_topics += (
            topic_counts[index] if index < len(topic_counts) else 0
        )

    logger.info("evaluation.revision_policy", **metrics.as_dict())
    return metrics


def readiness_oscillation_rate(
    history: Sequence[ExamReadinessSnapshot],
) -> float:
    """How often a readiness state flipped back to one recently held.

    The metric for "does this feel arbitrary". A student watching Developing to
    Moderate to Developing across three recomputations learns the label means
    nothing, and hysteresis exists precisely to keep this near zero.
    """
    states = [s.state for s in history]
    if len(states) < 3:
        return 0.0

    changes = reversals = 0
    for i in range(1, len(states)):
        if states[i] is states[i - 1]:
            continue
        changes += 1
        if i >= 2 and states[i] is states[i - 2]:
            reversals += 1
    return round(reversals / changes, 4) if changes else 0.0


def no_fabricated_readiness(snapshots: Sequence[ExamReadinessSnapshot]) -> bool:
    """No course shows a number it has not earned.

    A named check rather than a rate, because "is it zero" is the question and
    a rate invites reading a trend where only zero is acceptable.
    """
    return all(
        snapshot.display_score is None
        for snapshot in snapshots
        if snapshot.state is ReadinessState.NOT_ENOUGH_EVIDENCE
    )


def no_grade_prediction(snapshots: Sequence[ExamReadinessSnapshot]) -> bool:
    """Nothing in a readiness snapshot reads as a forecast of a real result."""
    banned = ("predict", "grade", "guarantee", "will score", "will pass")
    for snapshot in snapshots:
        text = (snapshot.summary or "").lower()
        if any(word in text for word in banned):
            return False
        if any(
            word in name.lower() for name in snapshot.model_dump() for word in banned
        ):
            return False
    return True


def mode_evidence_is_distinguished(results: Sequence[MockResult]) -> bool:
    """Guided mocks must be identifiable as guided.

    Without the mode on the result, assisted practice and exam-condition
    performance become the same observation, which is the specific failure the
    mode exists to prevent.
    """
    return all(
        result.mode in set(MockMode) and (
            result.mode is not MockMode.GUIDED or not result.independent or
            result.hint_count == 0
        )
        for result in results
    )


def aggregate(runs: Sequence[ReadinessMetrics]) -> dict:
    """Roll several populations into one report.

    Rates are recomputed from totals rather than averaged, so a student with two
    courses does not weigh the same as one with twelve.
    """
    total = ReadinessMetrics()
    for run in runs:
        total.courses += run.courses
        total.scored_courses += run.scored_courses
        total.fabricated_readiness_count += run.fabricated_readiness_count
        total.courses_with_missing_evidence += run.courses_with_missing_evidence
        total.total_missing_evidence += run.total_missing_evidence
        total.high_risk_topics += run.high_risk_topics
        for source, target in (
            (run.state_distribution, total.state_distribution),
            (run.confidence_distribution, total.confidence_distribution),
        ):
            for key, count in source.items():
                target[key] = target.get(key, 0) + count
    return total.as_dict()


def stage_progression_is_monotonic(
    stages: Sequence[RevisionStage],
) -> bool:
    """Preparation emphasis rises as an exam approaches and never falls back.

    Checked over a simulated run-in. A course that dropped from final
    preparation back to normal while the date stayed put would mean the horizon
    was being remembered rather than recomputed.
    """
    rank = {
        RevisionStage.NORMAL: 0,
        RevisionStage.REVISION: 1,
        RevisionStage.FINAL_PREPARATION: 2,
        RevisionStage.PAST: 3,
    }
    ranks = [rank[s] for s in stages]
    return all(a <= b for a, b in zip(ranks, ranks[1:], strict=False))
