"""The pedagogical state machine."""

from __future__ import annotations

import structlog

from app.tutor.policy import PedagogyPolicy, get_policy
from app.tutor.schemas import (
    BranchAction,
    CorrectnessState,
    LearningSessionPlan,
    LessonStep,
    SessionBranchDecision,
    SessionState,
    StepRecord,
    StepStatus,
    StepType,
    StudentAnswerEvaluation,
)

logger = structlog.get_logger(__name__)


class InvalidTransition(Exception):
    """Raised when a caller asks for a transition the machine does not allow."""

    def __init__(self, current: SessionState, requested: SessionState) -> None:
        super().__init__(f"{current.value} -> {requested.value}")
        self.current = current
        self.requested = requested


# Every working state, because a student can pause anywhere.
_RESUMABLE_TARGETS = frozenset(
    {
        SessionState.STARTED,
        SessionState.ACTIVATION,
        SessionState.EXPLANATION,
        SessionState.INTERACTION,
        SessionState.FEEDBACK,
        SessionState.REPAIR,
        SessionState.CHECK,
        SessionState.SUMMARY,
    }
)

# A tab closes during any step; a provider fails during any generation.
_ALWAYS_AVAILABLE = frozenset(
    {SessionState.PAUSED, SessionState.EXITED_PARTIAL, SessionState.FAILED}
)


TRANSITIONS: dict[SessionState, frozenset[SessionState]] = {
    SessionState.PLANNED: frozenset(
        {
            SessionState.STARTED,
            SessionState.BLOCKED_INSUFFICIENT_EVIDENCE,
        }
    )
    | _ALWAYS_AVAILABLE,
    SessionState.STARTED: frozenset(
        {
            SessionState.ACTIVATION,
            SessionState.EXPLANATION,
            SessionState.INTERACTION,
            SessionState.CHECK,
            SessionState.SUMMARY,
        }
    )
    | _ALWAYS_AVAILABLE,
    SessionState.ACTIVATION: frozenset(
        {
            SessionState.EXPLANATION,
            SessionState.INTERACTION,
            SessionState.FEEDBACK,
        }
    )
    | _ALWAYS_AVAILABLE,
    SessionState.EXPLANATION: frozenset(
        {
            SessionState.EXPLANATION,
            SessionState.INTERACTION,
            SessionState.CHECK,
            SessionState.SUMMARY,
        }
    )
    | _ALWAYS_AVAILABLE,
    SessionState.INTERACTION: frozenset({SessionState.FEEDBACK})
    | _ALWAYS_AVAILABLE,
    SessionState.FEEDBACK: frozenset(
        {
            SessionState.REPAIR,
            SessionState.CHECK,
            SessionState.EXPLANATION,
            SessionState.INTERACTION,
            SessionState.SUMMARY,
        }
    )
    | _ALWAYS_AVAILABLE,
    SessionState.REPAIR: frozenset(
        {
            SessionState.INTERACTION,
            SessionState.CHECK,
            SessionState.EXPLANATION,
            SessionState.FEEDBACK,
            SessionState.SUMMARY,
        }
    )
    | _ALWAYS_AVAILABLE,
    SessionState.CHECK: frozenset(
        {
            SessionState.FEEDBACK,
            SessionState.INTERACTION,
            SessionState.EXPLANATION,
            SessionState.SUMMARY,
        }
    )
    | _ALWAYS_AVAILABLE,
    SessionState.SUMMARY: frozenset({SessionState.COMPLETED, SessionState.EXPLANATION})
    | _ALWAYS_AVAILABLE,
    # Terminal: re-entering would let an edit rewrite what a student was told.
    SessionState.COMPLETED: frozenset(),
    SessionState.PAUSED: _RESUMABLE_TARGETS
    | frozenset({SessionState.EXITED_PARTIAL, SessionState.COMPLETED}),
    SessionState.EXITED_PARTIAL: _RESUMABLE_TARGETS
    | frozenset({SessionState.COMPLETED}),
    # Either makes a blocked session startable without losing its identity.
    SessionState.BLOCKED_INSUFFICIENT_EVIDENCE: frozenset(
        {SessionState.PLANNED, SessionState.STARTED, SessionState.EXITED_PARTIAL}
    ),
    # An outage must not cost progress, so FAILED resumes at the step reached.
    SessionState.FAILED: _RESUMABLE_TARGETS
    | frozenset({SessionState.EXITED_PARTIAL, SessionState.COMPLETED}),
}


# Which state a session is in while a given kind of step is on screen.
_STEP_STATES: dict[StepType, SessionState] = {
    StepType.ACTIVATE: SessionState.ACTIVATION,
    StepType.GOAL: SessionState.EXPLANATION,
    StepType.EXPLAIN: SessionState.EXPLANATION,
    StepType.EXAMPLE: SessionState.EXPLANATION,
    StepType.DIAGRAM: SessionState.EXPLANATION,
    StepType.PREDICTION: SessionState.INTERACTION,
    StepType.RECALL: SessionState.INTERACTION,
    StepType.CLASSIFICATION: SessionState.INTERACTION,
    StepType.WORKED_PROBLEM: SessionState.INTERACTION,
    StepType.REFLECTION: SessionState.INTERACTION,
    StepType.KNOWLEDGE_CHECK: SessionState.CHECK,
    StepType.MISCONCEPTION_REPAIR: SessionState.REPAIR,
    StepType.SUMMARY: SessionState.SUMMARY,
    StepType.CLOSE: SessionState.SUMMARY,
}


def state_for_step(step_type: StepType) -> SessionState:
    """The session state that goes with showing this kind of step."""
    return _STEP_STATES.get(step_type, SessionState.EXPLANATION)


def can_transition(current: SessionState, requested: SessionState) -> bool:
    return requested in TRANSITIONS.get(current, frozenset())


def transition(current: SessionState, requested: SessionState) -> SessionState:
    """Move the session, or refuse."""
    if current is requested:
        return current
    if not can_transition(current, requested):
        raise InvalidTransition(current, requested)
    return requested


# --- branching --------------------------------------------------------------------


def _through_feedback(current: SessionState, target: SessionState) -> SessionState:
    """Reach a state that always follows feedback."""
    return transition(transition(current, SessionState.FEEDBACK), target)


def _repeated_misconception(
    evaluation: StudentAnswerEvaluation, record: StepRecord
) -> str | None:
    """A misconception seen before on this step, and seen again now."""
    previous = set(record.misconception_codes)
    for observation in evaluation.misconceptions:
        if observation.misconception_code in previous:
            return observation.misconception_code
    return None


def decide_branch(
    evaluation: StudentAnswerEvaluation,
    record: StepRecord,
    plan: LearningSessionPlan,
    current_step: LessonStep,
    current_state: SessionState,
    policy: PedagogyPolicy | None = None,
) -> SessionBranchDecision:
    """What the session does with this answer."""
    active = policy or get_policy()
    hints = active.hints
    attempts = record.attempts

    if evaluation.correctness_state is CorrectnessState.NOT_ANSWERED:
        return SessionBranchDecision(
            action=BranchAction.RE_CHECK,
            next_state=transition(current_state, SessionState.INTERACTION),
            next_step_uuid=current_step.uuid,
            hint_level=record.hint_level,
            reason_code="no_answer_given",
            detail="Nothing was submitted, so the question stands.",
        )

    if evaluation.correctness_state is CorrectnessState.CORRECT:
        following = _next_pending(plan, current_step)
        return SessionBranchDecision(
            action=BranchAction.CONTINUE if following else BranchAction.CLOSE,
            next_state=_state_after(current_state, plan, following),
            next_step_uuid=following.uuid if following else None,
            hint_level=record.hint_level,
            reason_code="answer_correct",
            detail="",
        )

    if evaluation.correctness_state is CorrectnessState.PARTIALLY_CORRECT:
        # Asking about the missing part beats hinting at what they half gave.
        return SessionBranchDecision(
            action=BranchAction.FOCUSED_FOLLOW_UP,
            next_state=transition(current_state, SessionState.FEEDBACK),
            next_step_uuid=current_step.uuid,
            hint_level=record.hint_level,
            reason_code="partially_correct",
            detail="Acknowledge what is right, then ask about what is missing.",
        )

    if evaluation.correctness_state is CorrectnessState.UNCLEAR:
        return SessionBranchDecision(
            action=BranchAction.RE_CHECK,
            next_state=transition(current_state, SessionState.FEEDBACK),
            next_step_uuid=current_step.uuid,
            hint_level=record.hint_level,
            reason_code="answer_unclear",
            detail="Ask the student to say more before judging the answer.",
        )

    # --- incorrect ---------------------------------------------------------------

    recommendations: list[str] = []
    repeated = _repeated_misconception(evaluation, record)
    distinct_failures = attempts

    if distinct_failures >= hints.failures_before_prerequisite_check:
        # Repeated failure is more often a gap underneath than a bad explanation.
        recommendations.append("prerequisite_check_recommended")
        return SessionBranchDecision(
            action=BranchAction.PREREQUISITE_CHECK,
            next_state=_through_feedback(current_state, SessionState.REPAIR),
            next_step_uuid=current_step.uuid,
            hint_level=hints.reveal_at,
            reason_code="repeated_failure",
            detail=(
                "The concept underneath this one may need checking before "
                "continuing here."
            ),
            recommendations=recommendations,
        )

    if repeated and attempts >= hints.misconception_repeats_before_repair:
        return SessionBranchDecision(
            action=BranchAction.MISCONCEPTION_REPAIR,
            next_state=_through_feedback(current_state, SessionState.REPAIR),
            next_step_uuid=current_step.uuid,
            hint_level=record.hint_level,
            reason_code=f"misconception:{repeated}",
            detail="Name the confusion and contrast it before asking again.",
            recommendations=["misconception_repair_inserted"],
        )

    level = hints.level_for_attempt(attempts)
    if level >= hints.reveal_at or attempts >= hints.maximum_attempts:
        # Moving on respects the student's time; a sixth attempt does not.
        following = _next_pending(plan, current_step)
        return SessionBranchDecision(
            action=BranchAction.SIMPLER_EXAMPLE,
            next_state=_through_feedback(current_state, SessionState.REPAIR),
            next_step_uuid=current_step.uuid,
            hint_level=hints.reveal_at,
            reason_code="hint_ladder_exhausted",
            detail="Explain it fully, show a smaller example, then move on.",
            recommendations=["topic_needs_revisiting"]
            + ([] if following else ["session_ending"]),
        )

    return SessionBranchDecision(
        action=BranchAction.HINT,
        next_state=transition(current_state, SessionState.FEEDBACK),
        next_step_uuid=current_step.uuid,
        hint_level=level,
        reason_code="answer_incorrect",
        detail="Give the next hint rather than the answer.",
    )


def _next_pending(
    plan: LearningSessionPlan, current: LessonStep
) -> LessonStep | None:
    """The next step still to be done after this one."""
    for step in sorted(plan.steps, key=lambda s: s.sequence):
        if step.sequence <= current.sequence:
            continue
        if step.status is StepStatus.PENDING:
            return step
    return None


def _state_after(
    current_state: SessionState,
    plan: LearningSessionPlan,
    following: LessonStep | None,
) -> SessionState:
    """Where a correct answer leaves the session."""
    if following is None:
        return transition(current_state, SessionState.SUMMARY)
    target = state_for_step(following.step_type)
    if can_transition(current_state, target):
        return target
    # An unanticipated step order. FEEDBACK keeps the session alive and traces it.
    logger.warning(
        "tutor.branch_state_fallback",
        from_state=current_state.value,
        wanted=target.value,
        plan_uuid=str(plan.uuid),
    )
    return transition(current_state, SessionState.FEEDBACK)
