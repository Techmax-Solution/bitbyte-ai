"""Every weight and threshold exam preparation uses.

All of it here. A threshold buried where it is applied is one nobody can find,
tune or explain when a student asks why their readiness moved, so there are no
bare numbers anywhere else in this package.

**The readiness model is a weighted mean of eight components, gated.** The
weighted mean gives a score; the gates decide what state that score may claim.
This is the same shape as Phase 8's mastery model and for the same reason: a
good average can hide a course where half the topics have never been assessed,
and no amount of arithmetic on the covered half fixes that.

The components are deliberately not interchangeable. A student can be excellent
at everything they have been asked about and still not be ready, because
readiness is a claim about a whole course against a date.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from app.mastery.schemas import Confidence, MasteryState
from app.revision.schemas import (
    COMPONENT_WEIGHT_VERSION,
    MOCK_BLUEPRINT_VERSION,
    READINESS_CONFIDENCE_VERSION,
    READINESS_POLICY_VERSION,
    MockMode,
    ReadinessState,
    RevisionStage,
)


@dataclass(frozen=True)
class HorizonPolicy:
    """When a course changes what kind of work it needs.

    Two thresholds, both configurable, because a three-week revision run suits
    a final and is absurd for a weekly test. Neither forces anything: a student
    may enter revision whenever they choose, and the date only decides the
    default.
    """

    revision_starts_days: int = 21
    final_preparation_starts_days: int = 5
    # Below this, an exam is close enough that new first-time learning is a poor
    # use of the remaining hours unless the topic is genuinely required.
    discourage_new_learning_days: int = 3


@dataclass(frozen=True)
class RiskWeights:
    """What makes a topic worth revision time.

    Summed, not ranked. A topic that is weak *and* stale *and* a prerequisite is
    a different proposition from one that is merely weak, and an if/else ladder
    would lose exactly the cases worth catching.

    Deliberately not "lowest mastery first": a topic nobody has ever been asked
    about scores highly here, because missing evidence is a risk even when
    nothing suggests the student is weak.
    """

    mastery_gap: float = 0.30
    low_confidence: float = 0.12
    never_assessed: float = 0.25
    retrieval_overdue: float = 0.18
    unresolved_misconception: float = 0.20
    prerequisite_risk: float = 0.15
    recent_failure: float = 0.15
    cumulative_practice_gap: float = 0.08
    mock_weakness: float = 0.22
    # Proximity multiplies the whole score rather than adding to it: an exam
    # next week raises everything, and raising a well-evidenced topic as much
    # as a weak one would flatten the ordering exactly when it matters most.
    proximity_multiplier_max: float = 1.4

    # Days without retrieval before a topic counts as overdue.
    retrieval_overdue_days: float = 14.0
    # A topic at or above this mastery score is treated as strong.
    strong_score_floor: float = 0.78
    high_risk_floor: float = 0.6


@dataclass(frozen=True)
class MockPolicy:
    """What makes a mock meaningful, and what makes one impossible."""

    # Share of the confirmed map needing usable material before a full-scope
    # mock is offered. Below it, a reduced-scope mock is offered instead, with
    # the limitation stated rather than implied.
    minimum_scope_coverage: float = 0.7
    # Below this there is not enough of a course to simulate at all.
    minimum_viable_coverage: float = 0.35

    default_question_count: int = 30
    minimum_question_count: int = 8
    maximum_question_count: int = 60
    default_duration_minutes: int = 90

    # A mock simulates course breadth, so no topic may dominate it however
    # weak the student is on that topic. Targeted practice belongs elsewhere.
    maximum_topic_share: float = 0.35
    minimum_questions_per_topic: int = 1

    # Shape of a mock, as shares of its questions. Chosen to resemble a written
    # paper rather than a quiz: more application than recognition.
    difficulty_mix: dict[str, float] = field(
        default_factory=lambda: {"easy": 0.25, "medium": 0.5, "hard": 0.25}
    )
    skill_mix: dict[str, float] = field(
        default_factory=lambda: {
            "recall": 0.2,
            "understanding": 0.3,
            "application": 0.35,
            "analysis": 0.15,
        }
    )

    # Below this share of the requested questions, a mock is not worth sitting
    # and the shortfall is reported instead of being padded.
    minimum_fulfilment: float = 0.6

    # How long before the same question may appear in another mock. Retaking an
    # identical paper measures memory of the paper.
    question_reuse_days: float = 14.0
    # How long before an identical mock may be retaken at all.
    mock_retake_days: float = 3.0

    # What each mode's evidence is worth. A guided mock with hints is real
    # practice and is not a simulation, and the gap is what these encode.
    mode_evidence_factors: dict[MockMode, float] = field(
        default_factory=lambda: {
            MockMode.TIMED: 1.0,
            MockMode.UNTIMED: 0.85,
            MockMode.GUIDED: 0.5,
        }
    )


@dataclass(frozen=True)
class ComponentWeights:
    """How much each part of readiness counts.

    Coverage and mastery dominate because they answer the question being asked:
    does the student know the course. Mocks matter and are capped, because one
    paper is one observation and a single good mock must not carry a course
    nobody has otherwise assessed.
    """

    source_coverage: float = 0.15
    evidence_coverage: float = 0.20
    mastery: float = 0.25
    recency: float = 0.10
    independence: float = 0.10
    cumulative_practice: float = 0.08
    mock_performance: float = 0.07
    evidence_quality: float = 0.05

    def total(self) -> float:
        return (
            self.source_coverage + self.evidence_coverage + self.mastery
            + self.recency + self.independence + self.cumulative_practice
            + self.mock_performance + self.evidence_quality
        )


@dataclass(frozen=True)
class ReadinessThresholds:
    """What each readiness state requires.

    Entry and stay thresholds differ, so a student near a boundary does not
    watch the label flicker. The same hysteresis Phase 8 uses, for the same
    reason.
    """

    limited_enter: float = 0.30
    limited_stay: float = 0.25
    developing_enter: float = 0.50
    developing_stay: float = 0.44
    moderate_enter: float = 0.68
    moderate_stay: float = 0.62
    strong_enter: float = 0.82
    strong_stay: float = 0.76


@dataclass(frozen=True)
class ReadinessGates:
    """What a readiness claim needs beyond a good score.

    Where "no one-signal readiness" is enforced. A course can average well and
    still not support a claim of Strong, because Strong is a statement about the
    whole course and half of it may never have been assessed.
    """

    # Below this, readiness cannot be stated at all.
    minimum_topics: int = 2
    minimum_evidence_coverage: float = 0.25

    moderate_minimum_evidence_coverage: float = 0.5
    moderate_minimum_confidence: Confidence = Confidence.LOW

    strong_minimum_evidence_coverage: float = 0.75
    strong_minimum_source_coverage: float = 0.8
    strong_minimum_confidence: Confidence = Confidence.MEDIUM
    strong_requires_cumulative_practice: bool = True
    # A course with topics nobody has ever been asked about cannot be Strong,
    # whatever the assessed part looks like.
    strong_maximum_unassessed_share: float = 0.2

    # States that count as knowing a topic for the mastery component.
    secure_states: frozenset[MasteryState] = frozenset(
        {MasteryState.SECURE, MasteryState.STRONG}
    )


@dataclass(frozen=True)
class ReadinessConfidencePolicy:
    """How sure the readiness estimate should be.

    About the evidence, not the student. A course assessed thoroughly on half
    its topics supports a confident statement about that half and a low-
    confidence one about the course, and conflating those is how a student is
    told they are ready for material nobody has checked.
    """

    medium_minimum_evidence_coverage: float = 0.5
    high_minimum_evidence_coverage: float = 0.8

    medium_minimum_topics: int = 4
    high_minimum_topics: int = 4

    high_minimum_source_coverage: float = 0.85
    high_requires_mock: bool = True
    high_requires_cumulative_practice: bool = True

    # Evidence older than this drags confidence down however good it was.
    staleness_days: float = 30.0
    # Any invalidated evidence caps confidence: part of the basis is in doubt.
    invalidated_confidence_cap: Confidence = Confidence.MEDIUM
    # A mock covering only part of the course cannot support high confidence.
    mock_scope_floor_for_high: float = 0.7


@dataclass(frozen=True)
class RecencyPolicy:
    """How quickly retrieval evidence goes quiet.

    Applied to the recency component only. Old evidence still counts towards
    mastery - Phase 8 decides that - and what fades here is the claim that the
    student could do it *today*.
    """

    fresh_days: float = 7.0
    stale_days: float = 30.0
    minimum_recency_factor: float = 0.2


@dataclass(frozen=True)
class ChangePolicy:
    """What counts as a readiness change worth reporting."""

    material_score_delta: float = 0.07
    emit_on_state_change: bool = True
    emit_on_confidence_change: bool = True


@dataclass(frozen=True)
class PreparationPolicy:
    """Rough costs, used only to notice when a plan cannot fit.

    Estimates, not a schedule. They exist so Phase 9 can say "this is more than
    the time available" rather than handing Phase 4 six hours of work for a
    ninety-minute evening and letting it discover the problem.
    """

    minutes_per_targeted_practice: int = 20
    minutes_per_revision_note: int = 10
    minutes_per_flashcard_review: int = 10
    minutes_per_cumulative_quiz: int = 25
    minutes_per_misconception_repair: int = 15
    minutes_per_light_review: int = 8
    minutes_per_mock: int = 90


@dataclass(frozen=True)
class RevisionPolicyConfig:
    """Everything exam preparation is configured by."""

    horizon: HorizonPolicy = field(default_factory=HorizonPolicy)
    risk: RiskWeights = field(default_factory=RiskWeights)
    mock: MockPolicy = field(default_factory=MockPolicy)
    weights: ComponentWeights = field(default_factory=ComponentWeights)
    thresholds: ReadinessThresholds = field(default_factory=ReadinessThresholds)
    gates: ReadinessGates = field(default_factory=ReadinessGates)
    confidence: ReadinessConfidencePolicy = field(
        default_factory=ReadinessConfidencePolicy
    )
    recency: RecencyPolicy = field(default_factory=RecencyPolicy)
    change: ChangePolicy = field(default_factory=ChangePolicy)
    preparation: PreparationPolicy = field(default_factory=PreparationPolicy)

    readiness_policy_version: str = READINESS_POLICY_VERSION
    component_weight_version: str = COMPONENT_WEIGHT_VERSION
    confidence_policy_version: str = READINESS_CONFIDENCE_VERSION
    blueprint_version: str = MOCK_BLUEPRINT_VERSION


@lru_cache
def get_policy() -> RevisionPolicyConfig:
    """The policy in force. Cached: immutable and read on every calculation."""
    return RevisionPolicyConfig()


def stage_for(
    days_remaining: int | None, policy: RevisionPolicyConfig
) -> RevisionStage:
    """Which stage a horizon implies, before any student choice is applied."""
    if days_remaining is None:
        return RevisionStage.NORMAL
    if days_remaining < 0:
        return RevisionStage.PAST
    if days_remaining <= policy.horizon.final_preparation_starts_days:
        return RevisionStage.FINAL_PREPARATION
    if days_remaining <= policy.horizon.revision_starts_days:
        return RevisionStage.REVISION
    return RevisionStage.NORMAL


def enter_threshold(state: ReadinessState, policy: RevisionPolicyConfig) -> float:
    return {
        ReadinessState.LIMITED: policy.thresholds.limited_enter,
        ReadinessState.DEVELOPING: policy.thresholds.developing_enter,
        ReadinessState.MODERATE: policy.thresholds.moderate_enter,
        ReadinessState.STRONG: policy.thresholds.strong_enter,
    }.get(state, 0.0)


def stay_threshold(state: ReadinessState, policy: RevisionPolicyConfig) -> float:
    """Lower than entry, so a state earned over weeks survives one bad day."""
    return {
        ReadinessState.LIMITED: policy.thresholds.limited_stay,
        ReadinessState.DEVELOPING: policy.thresholds.developing_stay,
        ReadinessState.MODERATE: policy.thresholds.moderate_stay,
        ReadinessState.STRONG: policy.thresholds.strong_stay,
    }.get(state, 0.0)
