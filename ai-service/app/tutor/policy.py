"""Pedagogy policy.

Every number the tutor teaches by, in one place, under a version.

The same argument as `planning/policy.py`, and it applies harder here. Whether
a wrong answer earns a hint or a worked step, how many words a step may run to,
how much a correct answer after two hints is worth - these are guesses about
how people learn, made before watching anybody learn. They will be wrong, they
will be changed, and a session generated under the old numbers has to stay
explainable rather than being reinterpreted under the new ones.

`PEDAGOGY_VERSION` in `schemas.py` is bumped whenever a value here changes
output, and it is stored on every plan and every completion.
"""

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
    """How long a step may be.

    The caps are the whole point of the phase. Given no limit a model writes an
    essay, the student scrolls, and nothing is learned that could not have been
    learned from the slides. A step explains one thing and then asks for
    something back.

    `hard_cap_words` is where generated text is truncated at a sentence
    boundary and flagged, rather than shown in full. Truncation is ugly; a
    thousand-word "step" is worse, and the flag makes the failure visible in
    metrics instead of only to the student.
    """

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
    """How long each kind of step is assumed to take.

    Minutes, deliberately small. These are what the plan is fitted to, so an
    optimistic number here produces a lesson the student cannot finish in the
    slot Phase 4 gave them.
    """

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

    # Below this, there is no room for a lesson with an interaction in it, and
    # the honest answer is a single explanation plus one check.
    minimum_session_minutes: int = 5
    # A session longer than this is two sessions. The planner should not be
    # producing them, and honouring one would mean a lesson nobody finishes.
    maximum_session_minutes: int = 45

    def minutes_for(self, step_type: StepType) -> int:
        return self.per_step_minutes.get(step_type.value, 2)


@dataclass(frozen=True)
class HintPolicy:
    """How help escalates.

    The ladder exists because revealing the answer to a first wrong attempt
    teaches nothing and is the single easiest way to build an answer machine.
    It also exists because refusing to ever reveal it is cruelty dressed as
    pedagogy: after `maximum_attempts` the student gets the explanation.
    """

    # Escalate one rung per failed attempt, so attempt 2 gets a directional
    # hint and attempt 5 gets the explanation.
    escalate_per_attempt: int = 1
    maximum_attempts: int = 4
    # The rung at which a wrong answer stops being retried and the session
    # moves on with the concept explained.
    reveal_at: HintLevel = HintLevel.FULL_EXPLANATION

    # Two wrong attempts showing the same misconception is a pattern; one is an
    # accident. Repair fires on the pattern.
    misconception_repeats_before_repair: int = 2
    # A third failure after repair is a signal about the foundation rather than
    # about this topic, so a prerequisite check is recommended.
    failures_before_prerequisite_check: int = 3
    # Below this, a distractor match is not confident enough to name a
    # misconception. An invented diagnosis is worse than none.
    minimum_misconception_confidence: float = 0.5

    def level_for_attempt(self, attempt: int) -> HintLevel:
        """The hint level a given failed attempt earns."""
        raw = min(attempt * self.escalate_per_attempt, int(HintLevel.FULL_EXPLANATION))
        return HintLevel(max(0, raw))


@dataclass(frozen=True)
class EvidencePolicy:
    """What an observation is worth.

    Phase 5 classifies; Phase 8 concludes. The classification still matters,
    because the difference between "read the page" and "predicted the output
    unaided" is the difference between activity and learning, and a consumer
    that cannot see it will treat scrolling as progress.
    """

    # Passive activity. Recorded so a session can be reconstructed, worth
    # nothing as evidence about the student.
    passive_strength: EvidenceStrength = EvidenceStrength.NONE

    # Recognition is easier than production, so a multiple-choice hit is worth
    # less than an explanation in the student's own words.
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
        """How much one interaction is worth as evidence.

        Four things pull the value down and none of them pushes it above
        STRONG, because one answer is never mastery however well it went.
        """
        if evidence_type is LearningEvidenceType.STEP_VIEWED:
            return self.passive_strength
        undecidable = {CorrectnessState.NOT_ANSWERED, CorrectnessState.UNCLEAR}
        if correctness is None or correctness in undecidable:
            return EvidenceStrength.NONE
        if correctness is CorrectnessState.INCORRECT:
            # A wrong answer is real evidence - it is why misconception repair
            # exists - but it is evidence of a gap, not a graded outcome.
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

        # Text the extractor read badly cannot back a strong claim about
        # whether the student understood it.
        if source_quality in {"low", "unusable"} and base is EvidenceStrength.STRONG:
            base = EvidenceStrength.MODERATE
        return base


@dataclass(frozen=True)
class MemoryPolicy:
    """How much conversation travels with a request.

    Sending the whole transcript every turn costs money linearly in session
    length and buys almost nothing: the useful context is the last few
    exchanges plus the lesson state, which is structured and small.
    """

    recent_turns: int = 6
    summary_after_turns: int = 10
    maximum_summary_words: int = 60


@dataclass(frozen=True)
class SessionTemplate:
    """The step sequence for one kind of session, longest form first.

    Trimming a long template down to a budget is safer than growing a short one
    up: the full sequence is the pedagogically complete one, and what a short
    slot loses is stated here rather than improvised.

    `essential` steps survive every trim. A session with no goal and no
    interaction is a page of text, which is the thing this phase replaces.
    """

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
    """The policy in force.

    Cached because it is a constant at runtime, and a function because a later
    phase will want per-course or per-student variants without every caller
    changing.
    """
    return PedagogyPolicy()
