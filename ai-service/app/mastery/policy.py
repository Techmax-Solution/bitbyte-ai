"""Every weight and threshold the mastery model uses."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from app.assessments.schemas import Difficulty, QualityConfidence, SkillType
from app.mastery.schemas import (
    CONFIDENCE_POLICY_VERSION,
    MASTERY_POLICY_VERSION,
    RECENCY_POLICY_VERSION,
    WEIGHT_CONFIG_VERSION,
    Confidence,
)
from app.planning.schemas import MasteryState
from app.tutor.schemas import EvidenceSource, HintLevel


@dataclass(frozen=True)
class EvidenceWeights:
    """How informative one observation is, by its properties."""

    # --- validity -----------------------------------------------------------
    # Disputed is reduced, not dropped: most reports are not upheld.
    valid_factor: float = 1.0
    disputed_factor: float = 0.25
    invalid_factor: float = 0.0

    # Real learning, but not evidence about the course.
    supplementary_factor: float = 0.0

    # --- where the evidence came from ---------------------------------------
    # A scored quiz is the strongest observation; a flashcard tap the weakest.
    source_factors: dict[EvidenceSource, float] = field(
        default_factory=lambda: {
            EvidenceSource.TOPIC_QUIZ: 1.0,
            EvidenceSource.CUMULATIVE_QUIZ: 1.0,
            EvidenceSource.REVISION_QUIZ: 1.0,
            EvidenceSource.LESSON_KNOWLEDGE_CHECK: 0.6,
            EvidenceSource.LESSON_INTERACTION: 0.5,
            EvidenceSource.TUTOR_EXCHANGE: 0.4,
            EvidenceSource.FLASHCARD_REVIEW: 0.3,
            EvidenceSource.LESSON_STEP: 0.0,
        }
    )

    # --- what the question asked for ----------------------------------------
    # Applying knowledge says more than recognising a definition.
    skill_factors: dict[SkillType, float] = field(
        default_factory=lambda: {
            SkillType.RECALL: 0.85,
            SkillType.UNDERSTANDING: 1.0,
            SkillType.PROCEDURAL: 1.1,
            SkillType.APPLICATION: 1.25,
            SkillType.ANALYSIS: 1.3,
            SkillType.TRANSFER: 1.35,
        }
    )

    difficulty_factors: dict[Difficulty, float] = field(
        default_factory=lambda: {
            Difficulty.EASY: 0.8,
            Difficulty.MEDIUM: 1.0,
            Difficulty.HARD: 1.25,
        }
    )

    # --- how much help was taken --------------------------------------------
    # Hinted success is still success, and still weaker than unaided success.
    hint_factors: dict[HintLevel, float] = field(
        default_factory=lambda: {
            HintLevel.NONE: 1.0,
            HintLevel.DIRECTIONAL: 0.8,
            HintLevel.STRONGER: 0.65,
            HintLevel.WORKED_STEP: 0.5,
            HintLevel.FULL_EXPLANATION: 0.4,
        }
    )

    # A later attempt is weaker than first time, floored: they kept going.
    retry_factor_per_attempt: float = 0.85
    retry_factor_floor: float = 0.45

    # --- how trustworthy the material and the question were -----------------
    source_quality_factors: dict[str, float] = field(
        default_factory=lambda: {
            "high": 1.0,
            "medium": 0.85,
            "low": 0.5,
            "unusable": 0.0,
            "unknown": 0.8,
        }
    )
    question_quality_factors: dict[QualityConfidence, float] = field(
        default_factory=lambda: {
            QualityConfidence.HIGH: 1.0,
            QualityConfidence.MEDIUM: 0.85,
            QualityConfidence.LOW: 0.5,
        }
    )

    # --- retrieval spacing ---------------------------------------------------
    # Remembering a week later is retention; answering again in minutes is not.
    delayed_retrieval_bonus: float = 1.4
    same_session_repeat_factor: float = 0.35
    # Below a day is the same study session for most students.
    delayed_retrieval_hours: float = 20.0


@dataclass(frozen=True)
class RecencyPolicy:
    """How evidence loses influence as it ages."""

    half_life_days: float = 45.0
    minimum_recency_factor: float = 0.25
    # What counts as "recent", and how a run of failures is spotted.
    recent_window_days: float = 14.0


@dataclass(frozen=True)
class StateThresholds:
    """What each state requires, and what it takes to lose it."""

    emerging_enter: float = 0.30
    emerging_stay: float = 0.25
    developing_enter: float = 0.50
    developing_stay: float = 0.44
    secure_enter: float = 0.70
    secure_stay: float = 0.63
    strong_enter: float = 0.85
    strong_stay: float = 0.78


@dataclass(frozen=True)
class StateGates:
    """What evidence a state needs, beyond a good score."""

    # Below this, the honest answer is that nobody knows.
    minimum_evidence_weight: float = 0.8
    minimum_evidence_events: int = 2

    # Gated on weight too: counting events alone lets one flashcard tip a state.
    secure_minimum_weight: float = 3.0
    strong_minimum_weight: float = 6.0

    # Secure means repeated appropriate success with reasonable independence.
    secure_minimum_events: int = 4
    secure_minimum_independent: int = 2
    secure_minimum_distinct_days: int = 2
    secure_minimum_confidence: Confidence = Confidence.MEDIUM

    # Strong also means breadth and durability: it survived a delay.
    strong_minimum_events: int = 6
    strong_minimum_independent: int = 4
    strong_minimum_distinct_days: int = 3
    strong_minimum_varieties: int = 2
    strong_requires_application: bool = True
    strong_requires_delayed_retrieval: bool = True
    strong_minimum_confidence: Confidence = Confidence.HIGH

    # A topic with mostly unevidenced subskills cannot be Strong.
    strong_minimum_subskill_coverage: float = 0.75
    secure_minimum_subskill_coverage: float = 0.5

    # Success arriving mostly after hints is not independent mastery.
    maximum_hint_dependent_share: float = 0.5


@dataclass(frozen=True)
class ConfidencePolicy:
    """How sure the model should be that the estimate is right."""

    # Weighted evidence needed before confidence can reach each band.
    medium_minimum_weight: float = 2.5
    high_minimum_weight: float = 6.0

    medium_minimum_events: int = 3
    high_minimum_events: int = 7

    # Twenty near-identical questions are one kind of evidence, not twenty.
    medium_minimum_varieties: int = 1
    high_minimum_varieties: int = 3

    high_minimum_distinct_days: int = 3
    high_minimum_independent: int = 3

    # Alternating right and wrong is a less certain picture than answering steadily.
    maximum_inconsistency_for_high: float = 0.28

    # The question is what the student understands now, and nobody asked lately.
    staleness_days: float = 60.0
    # Part of what the estimate rests on is itself in question.
    disputed_confidence_cap: Confidence = Confidence.MEDIUM
    # The student did not change; the target did.
    scope_expansion_confidence_cap: Confidence = Confidence.MEDIUM


@dataclass(frozen=True)
class MisconceptionPolicy:
    """When a confusion counts as a pattern, and when it counts as fixed."""

    # Seen this many times before it is a pattern rather than a bad moment.
    repeated_threshold: int = 2
    # Correct answers on the same ground needed to consider it resolved.
    clearing_threshold: int = 2
    # Getting it right once after correction is the weakest evidence of repair.
    repairing_threshold: int = 1
    # What an unresolved misconception costs, up to the cap.
    penalty_per_unresolved: float = 0.06
    maximum_penalty: float = 0.18
    # Stops counting against the student without being declared resolved.
    stale_after_days: float = 90.0


@dataclass(frozen=True)
class ChangePolicy:
    """What counts as a change worth reporting."""

    material_score_delta: float = 0.08
    emit_on_state_change: bool = True
    emit_on_confidence_change: bool = True
    emit_on_misconception_change: bool = True
    # Below this, a recomputation that moved nothing meaningful is silent.
    minimum_reportable_delta: float = 0.02


@dataclass(frozen=True)
class AdaptationPolicy:
    """When to suggest each kind of work to Phase 4."""

    # A topic this weak needs teaching rather than more testing.
    foundation_score_ceiling: float = 0.35
    # Good score, thin evidence: ask for more rather than re-teaching.
    evidence_gap_score_floor: float = 0.6
    # Strong recall with no application is a specific shape with its own signal.
    transfer_practice_recall_floor: float = 0.7
    # Days since the last success after which retention is worth checking.
    retention_risk_days: float = 21.0
    # A topic at or above this is worth doing less of, not none of.
    deprioritize_score_floor: float = 0.85
    # An inferred prerequisite should move a plan less than a stated one.
    dependency_evidence_weights: dict[str, float] = field(
        default_factory=lambda: {
            "explicit": 1.0,
            "structural": 0.7,
            "inferred": 0.45,
        }
    )
    prerequisite_weakness_ceiling: float = 0.5


@dataclass(frozen=True)
class MasteryPolicy:
    """Everything the mastery model is configured by."""

    weights: EvidenceWeights = field(default_factory=EvidenceWeights)
    recency: RecencyPolicy = field(default_factory=RecencyPolicy)
    thresholds: StateThresholds = field(default_factory=StateThresholds)
    gates: StateGates = field(default_factory=StateGates)
    confidence: ConfidencePolicy = field(default_factory=ConfidencePolicy)
    misconceptions: MisconceptionPolicy = field(default_factory=MisconceptionPolicy)
    change: ChangePolicy = field(default_factory=ChangePolicy)
    adaptation: AdaptationPolicy = field(default_factory=AdaptationPolicy)

    mastery_policy_version: str = MASTERY_POLICY_VERSION
    weight_config_version: str = WEIGHT_CONFIG_VERSION
    recency_policy_version: str = RECENCY_POLICY_VERSION
    confidence_policy_version: str = CONFIDENCE_POLICY_VERSION


@lru_cache
def get_policy() -> MasteryPolicy:
    """The policy in force."""
    return MasteryPolicy()


def enter_threshold(state: MasteryState, policy: MasteryPolicy) -> float:
    """The score needed to move up into a state."""
    return {
        MasteryState.EMERGING: policy.thresholds.emerging_enter,
        MasteryState.DEVELOPING: policy.thresholds.developing_enter,
        MasteryState.SECURE: policy.thresholds.secure_enter,
        MasteryState.STRONG: policy.thresholds.strong_enter,
    }.get(state, 0.0)


def stay_threshold(state: MasteryState, policy: MasteryPolicy) -> float:
    """The score needed to remain in a state already held."""
    return {
        MasteryState.EMERGING: policy.thresholds.emerging_stay,
        MasteryState.DEVELOPING: policy.thresholds.developing_stay,
        MasteryState.SECURE: policy.thresholds.secure_stay,
        MasteryState.STRONG: policy.thresholds.strong_stay,
    }.get(state, 0.0)
