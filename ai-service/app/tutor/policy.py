"""Pedagogy policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from app.tutor.schemas import (
    CorrectnessState,
    EvidenceStrength,
    HintLevel,
    InteractionType,
    LearningEvidenceType,
    SessionType,
    StepType,
)


@dataclass(frozen=True)
class ConcisionPolicy:
    """How long a step may be."""

    default_words: int = 90
    hard_cap_words: int = 220

    per_step_words: dict[str, int] = field(
        default_factory=lambda: {
            StepType.ACTIVATE.value: 45,
            StepType.GOAL.value: 40,
            StepType.EXPLAIN.value: 110,
            StepType.EXAMPLE.value: 120,
            StepType.DIAGRAM.value: 80,
            StepType.PREDICTION.value: 70,
            StepType.RECALL.value: 50,
            StepType.CLASSIFICATION.value: 70,
            StepType.WORKED_PROBLEM.value: 150,
            StepType.REFLECTION.value: 50,
            StepType.KNOWLEDGE_CHECK.value: 60,
            StepType.MISCONCEPTION_REPAIR.value: 90,
            StepType.SUMMARY.value: 80,
            StepType.CLOSE.value: 70,
        }
    )

    def words_for(self, step_type: StepType) -> int:
        return self.per_step_words.get(step_type.value, self.default_words)


@dataclass(frozen=True)
class TimingPolicy:
    """How long each kind of step is assumed to take."""

    per_step_minutes: dict[str, int] = field(
        default_factory=lambda: {
            StepType.ACTIVATE.value: 2,
            StepType.GOAL.value: 1,
            StepType.EXPLAIN.value: 3,
            StepType.EXAMPLE.value: 3,
            StepType.DIAGRAM.value: 2,
            StepType.PREDICTION.value: 3,
            StepType.RECALL.value: 2,
            StepType.CLASSIFICATION.value: 3,
            StepType.WORKED_PROBLEM.value: 5,
            StepType.REFLECTION.value: 2,
            StepType.KNOWLEDGE_CHECK.value: 3,
            StepType.MISCONCEPTION_REPAIR.value: 3,
            StepType.SUMMARY.value: 2,
            StepType.CLOSE.value: 1,
        }
    )

    # Below this the honest answer is one explanation plus one check.
    minimum_session_minutes: int = 5
    # Longer than this is two sessions; honouring one means nobody finishes.
    maximum_session_minutes: int = 45

    def minutes_for(self, step_type: StepType) -> int:
        return self.per_step_minutes.get(step_type.value, 2)


@dataclass(frozen=True)
class HintPolicy:
    """How help escalates."""

    # One rung per failed attempt: attempt 2 gets a hint, attempt 5 the explanation.
    escalate_per_attempt: int = 1
    maximum_attempts: int = 4
    # Where retrying stops and the session moves on with the concept explained.
    reveal_at: HintLevel = HintLevel.FULL_EXPLANATION

    # Two is a pattern, one is an accident. Repair fires on the pattern.
    misconception_repeats_before_repair: int = 2
    # A third failure is about the foundation, so a prerequisite check follows.
    failures_before_prerequisite_check: int = 3
    # An invented diagnosis is worse than none.
    minimum_misconception_confidence: float = 0.5

    def level_for_attempt(self, attempt: int) -> HintLevel:
        """The hint level a given failed attempt earns."""
        raw = min(attempt * self.escalate_per_attempt, int(HintLevel.FULL_EXPLANATION))
        return HintLevel(max(0, raw))


@dataclass(frozen=True)
class EvidencePolicy:
    """What an observation is worth."""

    # Recorded so a session can be reconstructed, worth nothing as evidence.
    passive_strength: EvidenceStrength = EvidenceStrength.NONE

    # Recognition is easier than production, so a hit is worth less than words.
    recognition_types: frozenset[InteractionType] = frozenset(
        {
            InteractionType.MULTIPLE_CHOICE,
            InteractionType.TRUE_FALSE,
            InteractionType.SELECT_OUTPUT,
            InteractionType.CLASSIFICATION,
            InteractionType.ORDERING,
        }
    )
    production_types: frozenset[InteractionType] = frozenset(
        {
            InteractionType.SHORT_ANSWER,
            InteractionType.EXPLAIN_REASONING,
            InteractionType.CALCULATION,
            InteractionType.CODE_COMPLETION,
            InteractionType.PREDICTION,
            InteractionType.FILL_BLANK,
        }
    )

    def strength_for(
        self,
        evidence_type: LearningEvidenceType,
        correctness: CorrectnessState | None,
        interaction_type: InteractionType | None,
        hint_level: HintLevel,
        source_quality: str = "high",
    ) -> EvidenceStrength:
        """How much one interaction is worth as evidence."""
        if evidence_type is LearningEvidenceType.STEP_VIEWED:
            return self.passive_strength
        undecidable = {CorrectnessState.NOT_ANSWERED, CorrectnessState.UNCLEAR}
        if correctness is None or correctness in undecidable:
            return EvidenceStrength.NONE
        if correctness is CorrectnessState.INCORRECT:
            # Real evidence of a gap, not a graded outcome.
            return EvidenceStrength.WEAK

        produced = interaction_type in self.production_types
        base = EvidenceStrength.MODERATE if produced else EvidenceStrength.WEAK
        if correctness is CorrectnessState.CORRECT and hint_level is HintLevel.NONE:
            base = EvidenceStrength.STRONG if produced else EvidenceStrength.MODERATE

        # Help given lowers what the answer proves, by one rung per two hints.
        if hint_level >= HintLevel.WORKED_STEP:
            base = EvidenceStrength.WEAK
        elif hint_level >= HintLevel.DIRECTIONAL and base is EvidenceStrength.STRONG:
            base = EvidenceStrength.MODERATE

        # Badly-read text cannot back a strong claim about understanding.
        if source_quality in {"low", "unusable"} and base is EvidenceStrength.STRONG:
            base = EvidenceStrength.MODERATE
        return base


@dataclass(frozen=True)
class MemoryPolicy:
    """How much conversation travels with a request."""

    recent_turns: int = 6
    summary_after_turns: int = 10
    maximum_summary_words: int = 60


@dataclass(frozen=True)
class SessionTemplate:
    """The step sequence for one kind of session, longest form first."""

    session_type: SessionType
    steps: tuple[StepType, ...]
    essential: frozenset[StepType]
    interaction_steps: frozenset[StepType]


def _template(
    session_type: SessionType,
    steps: tuple[StepType, ...],
    essential: tuple[StepType, ...],
    interactions: tuple[StepType, ...],
) -> SessionTemplate:
    return SessionTemplate(
        session_type=session_type,
        steps=steps,
        essential=frozenset(essential),
        interaction_steps=frozenset(interactions),
    )


_INTERACTIVE = (
    StepType.PREDICTION,
    StepType.RECALL,
    StepType.CLASSIFICATION,
    StepType.KNOWLEDGE_CHECK,
    StepType.WORKED_PROBLEM,
    StepType.ACTIVATE,
)


SESSION_TEMPLATES: dict[SessionType, SessionTemplate] = {
    SessionType.LEARN_NEW_TOPIC: _template(
        SessionType.LEARN_NEW_TOPIC,
        (
            StepType.ACTIVATE,
            StepType.GOAL,
            StepType.EXPLAIN,
            StepType.EXAMPLE,
            StepType.PREDICTION,
            StepType.KNOWLEDGE_CHECK,
            StepType.SUMMARY,
            StepType.CLOSE,
        ),
        (StepType.GOAL, StepType.EXPLAIN, StepType.KNOWLEDGE_CHECK, StepType.CLOSE),
        _INTERACTIVE,
    ),
    SessionType.PREREQUISITE_REVIEW: _template(
        SessionType.PREREQUISITE_REVIEW,
        (
            StepType.GOAL,
            StepType.RECALL,
            StepType.EXPLAIN,
            StepType.EXAMPLE,
            StepType.KNOWLEDGE_CHECK,
            StepType.CLOSE,
        ),
        (StepType.GOAL, StepType.RECALL, StepType.EXPLAIN, StepType.CLOSE),
        _INTERACTIVE,
    ),
    SessionType.REVIEW_TOPIC: _template(
        SessionType.REVIEW_TOPIC,
        (
            StepType.GOAL,
            StepType.RECALL,
            StepType.EXPLAIN,
            StepType.KNOWLEDGE_CHECK,
            StepType.CLOSE,
        ),
        (StepType.GOAL, StepType.RECALL, StepType.CLOSE),
        _INTERACTIVE,
    ),
    SessionType.MISCONCEPTION_REPAIR: _template(
        SessionType.MISCONCEPTION_REPAIR,
        (
            StepType.GOAL,
            StepType.MISCONCEPTION_REPAIR,
            StepType.EXAMPLE,
            StepType.PREDICTION,
            StepType.KNOWLEDGE_CHECK,
            StepType.CLOSE,
        ),
        (
            StepType.GOAL,
            StepType.MISCONCEPTION_REPAIR,
            StepType.KNOWLEDGE_CHECK,
            StepType.CLOSE,
        ),
        _INTERACTIVE,
    ),
    SessionType.EXPLAIN_CONCEPT: _template(
        SessionType.EXPLAIN_CONCEPT,
        (StepType.GOAL, StepType.EXPLAIN, StepType.EXAMPLE, StepType.RECALL,
         StepType.CLOSE),
        (StepType.GOAL, StepType.EXPLAIN, StepType.CLOSE),
        _INTERACTIVE,
    ),
    SessionType.GUIDED_PROBLEM: _template(
        SessionType.GUIDED_PROBLEM,
        (
            StepType.GOAL,
            StepType.EXPLAIN,
            StepType.WORKED_PROBLEM,
            StepType.PREDICTION,
            StepType.REFLECTION,
            StepType.CLOSE,
        ),
        (StepType.GOAL, StepType.WORKED_PROBLEM, StepType.CLOSE),
        _INTERACTIVE,
    ),
}


@dataclass(frozen=True)
class PedagogyPolicy:
    """Everything the tutor teaches by, as one value."""

    version: str = "1.0.0"
    concision: ConcisionPolicy = field(default_factory=ConcisionPolicy)
    timing: TimingPolicy = field(default_factory=TimingPolicy)
    hints: HintPolicy = field(default_factory=HintPolicy)
    evidence: EvidencePolicy = field(default_factory=EvidencePolicy)
    memory: MemoryPolicy = field(default_factory=MemoryPolicy)

    def template(self, session_type: SessionType) -> SessionTemplate:
        return SESSION_TEMPLATES[session_type]


@lru_cache
def get_policy() -> PedagogyPolicy:
    """The policy in force."""
    return PedagogyPolicy()
