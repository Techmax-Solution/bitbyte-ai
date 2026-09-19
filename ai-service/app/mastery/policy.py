"""Every weight and threshold the mastery model uses.

All of it lives here. A weight buried in the function that applies it is a
weight nobody can find, nobody can tune and nobody can explain six months later
when a student disputes an estimate, so there are no bare numbers anywhere else
in this package.

Each value below is named, documented, versioned and covered by a test. The
versions matter more than they look: a mastery estimate recorded in March must
stay explainable after the model is retuned in June, and the only way to do that
is to record which rules produced it.

**How the model is shaped, and why it is not a weighted average of correctness.**

Two separate axes, because they answer different questions:

- The **score** is a weighted mean of how right the answers were, where the
  weights say how *informative* each answer is. A hard application question
  answered unaided tells you more than the same student clicking through an
  easy multiple choice, so it counts for more.
- The **state** is not read off that score. It is gated on evidence properties
  the score cannot express: variety, independence, delayed retrieval, subskill
  coverage. This is what stops ten easy correct answers in one sitting from
  reaching Strong - the score would allow it and the gates do not.

That split is deliberate and is the answer to "8/10 = 80% mastery". The same
8/10 means different things, and the gates are where the difference lives.
"""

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
    """How informative one observation is, by its properties.

    These multiply together to weight a single event. They are about how much
    an observation *tells you*, never about how well the student did - accuracy
    is a separate number and these scale its influence, not its value.
    """

    # --- validity -----------------------------------------------------------
    #
    # Invalid evidence contributes nothing at all. Disputed evidence is reduced
    # rather than dropped: most reports are not upheld, so discarding it would
    # let any student delete inconvenient evidence by reporting the question.
    valid_factor: float = 1.0
    disputed_factor: float = 0.25
    invalid_factor: float = 0.0

    # Supplementary work is genuine learning and is not evidence about the
    # course, so by default it carries no weight in course mastery. Kept
    # configurable rather than hard-coded because it is a product decision.
    supplementary_factor: float = 0.0

    # --- where the evidence came from ---------------------------------------
    #
    # A scored quiz is the strongest observation this product makes. A question
    # asked mid-explanation is a teaching aid. A flashcard tap is the weakest of
    # all individually - the whole point of Phase 6's rule.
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
    #
    # Applying knowledge to something new says more than recognising a
    # definition. Not because recall is worthless, but because a student who can
    # only recognise has demonstrated less.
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
    #
    # Hinted success is still success and still evidence. It is not the same
    # evidence as unaided success, and the gap is what these encode. Discarding
    # it would tell a student that working through a hard question with help was
    # worth nothing.
    hint_factors: dict[HintLevel, float] = field(
        default_factory=lambda: {
            HintLevel.NONE: 1.0,
            HintLevel.DIRECTIONAL: 0.8,
            HintLevel.STRONGER: 0.65,
            HintLevel.WORKED_STEP: 0.5,
            HintLevel.FULL_EXPLANATION: 0.4,
        }
    )

    # Reaching the answer on a later attempt is weaker than reaching it first
    # time. Applied per extra attempt and floored, because a student who kept
    # going has still demonstrated something.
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
    #
    # Remembering something a week later is the evidence that matters for
    # retention. Answering it again five minutes after being told is relearning,
    # and counting the two the same is how a deck-tapping session starts looking
    # like durable knowledge.
    delayed_retrieval_bonus: float = 1.4
    same_session_repeat_factor: float = 0.35
    # Hours after which a retrieval counts as genuinely delayed. Below a day is
    # the same study session for most students.
    delayed_retrieval_hours: float = 20.0


@dataclass(frozen=True)
class RecencyPolicy:
    """How evidence loses influence as it ages.

    Exponential decay by half-life, so influence fades smoothly rather than
    falling off a cliff on an arbitrary day. Old evidence is never erased: a
    student who understood something two months ago probably still understands
    a good deal of it, and a model that forgot entirely would send them back to
    the beginning.

    The floor is what makes that concrete. However old the evidence, it keeps
    some weight, and the effect of age shows up mainly in *confidence* rather
    than in the estimate itself.
    """

    half_life_days: float = 45.0
    minimum_recency_factor: float = 0.25
    # Evidence inside this window counts as "recent" for the summary and for
    # detecting a run of recent failures.
    recent_window_days: float = 14.0


@dataclass(frozen=True)
class StateThresholds:
    """What each state requires, and what it takes to lose it.

    Two numbers per boundary rather than one. Entering a state needs a clearly
    better score than staying in it, so a student hovering at a boundary does
    not oscillate Developing -> Secure -> Developing with every answer. The gap
    between the pair is the hysteresis, and it is the difference between a
    product that feels stable and one that feels arbitrary.
    """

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
    """What evidence a state needs, beyond a good score.

    This is where "no one-signal mastery" is actually enforced. A student can
    have a perfect score and still not be Strong, because Strong is a claim
    about breadth and durability that a run of identical easy questions in one
    sitting does not support.
    """

    # Below this total weighted evidence, the honest answer is that nobody
    # knows. Roughly one solid quiz question, or several flashcard taps.
    minimum_evidence_weight: float = 0.8
    minimum_evidence_events: int = 2

    # Secure and Strong gate on weighted evidence as well as on a count of
    # events. Counting events alone lets the weakest evidence the product
    # collects tip a state: a single flashcard tap carries about a fifth of the
    # weight of a quiz answer, and without this it would still count as a whole
    # event towards Secure and could push a topic over the line by itself.
    secure_minimum_weight: float = 3.0
    strong_minimum_weight: float = 6.0

    # Secure means repeated appropriate success with reasonable independence.
    secure_minimum_events: int = 4
    secure_minimum_independent: int = 2
    secure_minimum_distinct_days: int = 2
    secure_minimum_confidence: Confidence = Confidence.MEDIUM

    # Strong additionally means breadth and durability: it survived a delay, and
    # it was shown in more than one way.
    strong_minimum_events: int = 6
    strong_minimum_independent: int = 4
    strong_minimum_distinct_days: int = 3
    strong_minimum_varieties: int = 2
    strong_requires_application: bool = True
    strong_requires_delayed_retrieval: bool = True
    strong_minimum_confidence: Confidence = Confidence.HIGH

    # A topic whose named subskills are mostly unevidenced cannot be Strong
    # however good the evidence on the one corner that was assessed.
    strong_minimum_subskill_coverage: float = 0.75
    secure_minimum_subskill_coverage: float = 0.5

    # Most success arriving only after hints is not independent mastery. Above
    # this share of hinted successes, Secure and Strong are withheld.
    maximum_hint_dependent_share: float = 0.5


@dataclass(frozen=True)
class ConfidencePolicy:
    """How sure the model should be that the estimate is right.

    Not the same thing as the estimate, and not derived from it. Confidence is
    about the evidence: how much there is, how varied, how recent, how
    independent, how consistent, and whether it covers the topic.

    A student with one correct hard answer may be plausibly Developing with Low
    confidence. A student with twelve varied delayed successes is High
    confidence whatever the score turns out to be.
    """

    # Weighted evidence needed before confidence can reach each band.
    medium_minimum_weight: float = 2.5
    high_minimum_weight: float = 6.0

    medium_minimum_events: int = 3
    high_minimum_events: int = 7

    # Distinct sources or skill types. Twenty near-identical multiple choice
    # questions are one kind of evidence repeated, not twenty kinds.
    medium_minimum_varieties: int = 1
    high_minimum_varieties: int = 3

    high_minimum_distinct_days: int = 3
    high_minimum_independent: int = 3

    # How spread out the accuracy is. A student alternating right and wrong has
    # produced a less certain picture than one answering consistently, even at
    # the same mean.
    maximum_inconsistency_for_high: float = 0.28

    # Evidence older than this pulls confidence down however good it was: the
    # question is what the student understands *now*.
    staleness_days: float = 60.0
    # Any disputed or invalidated evidence caps confidence, because part of what
    # the estimate rests on is itself in question.
    disputed_confidence_cap: Confidence = Confidence.MEDIUM
    # A topic whose scope recently expanded is less well understood than it was,
    # not because the student changed but because the target did.
    scope_expansion_confidence_cap: Confidence = Confidence.MEDIUM


@dataclass(frozen=True)
class MisconceptionPolicy:
    """When a confusion counts as a pattern, and when it counts as fixed."""

    # Seen this many times before it is a pattern rather than a bad moment.
    repeated_threshold: int = 2
    # Correct answers on the same ground needed to consider it resolved.
    clearing_threshold: int = 2
    # One clearing answer moves it to repairing rather than resolved: getting it
    # right once immediately after being corrected is the weakest possible
    # evidence that the confusion has gone.
    repairing_threshold: int = 1
    # How much an unresolved misconception pulls the score down, per
    # misconception, up to the cap.
    penalty_per_unresolved: float = 0.06
    maximum_penalty: float = 0.18
    # After this long with no further observation, a misconception stops
    # counting against the student without being declared resolved.
    stale_after_days: float = 90.0


@dataclass(frozen=True)
class ChangePolicy:
    """What counts as a change worth reporting.

    Announcing every tiny movement would train everyone to ignore the
    announcements, and would make the mastery display flicker daily for reasons
    no student caused.
    """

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
    # Good score, thin evidence: ask for more evidence rather than re-teaching
    # something the student may already know.
    evidence_gap_score_floor: float = 0.6
    # Strong recall and no application evidence is a specific, common shape and
    # gets its own signal rather than being treated as general weakness.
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
    """The policy in force.

    Cached because it is immutable and read on every evidence event.
    """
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
    """The score needed to remain in a state already held.

    Lower than the entry threshold on purpose. One weak answer should not
    undo a state that was earned over weeks.
    """
    return {
        MasteryState.EMERGING: policy.thresholds.emerging_stay,
        MasteryState.DEVELOPING: policy.thresholds.developing_stay,
        MasteryState.SECURE: policy.thresholds.secure_stay,
        MasteryState.STRONG: policy.thresholds.strong_stay,
    }.get(state, 0.0)
