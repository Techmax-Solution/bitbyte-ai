"""Session orchestration.

Start, advance, answer, pause, resume, close.

The design decision underneath all of it: **the service holds no session
state**. `LearningSessionState` arrives in every request and goes back with
every response, exactly as the planning snapshot does in Phase 4, and for the
same reason - two copies of a student's progress drift, and the copy that
drifts is always the one nobody is watching.

That one choice answers most of the hard requirements for free rather than
through careful handling:

- **Pause and resume** are not features. Laravel stores the state; sending it
  back is resuming.
- **A closed browser** loses nothing, because nothing was held here to lose.
- **A provider outage** cannot erase progress for the same reason. The failure
  is reported as retryable and the state comes back untouched.
- **Completed steps stay completed.** They arrive marked COMPLETED and the step
  generator refuses to rewrite them, so a refresh cannot change what a student
  was shown or invalidate the evidence recorded against it.
- **Laravel stays the system of record.** Nothing here decides that a session
  is finished or that an activity is done; it returns a completion *result* and
  Laravel writes the truth.

What this module does own is the pedagogy: which step is next, what a wrong
answer earns, when repair fires, and what evidence an exchange produced.
"""

from __future__ import annotations

from datetime import UTC, datetime

import structlog
from sqlalchemy.orm import Session

from app.tutor import events as evidence_events
from app.tutor import tutor as contextual_tutor
from app.tutor.evaluation import evaluate_answer
from app.tutor.evidence import (
    TopicEvidence,
    blocked_outcome,
    gather_question_evidence,
    gather_topic_evidence,
)
from app.tutor.planner import plan_lesson, plan_warnings
from app.tutor.policy import PedagogyPolicy, get_policy
from app.tutor.schemas import (
    BranchAction,
    ConfirmedTopicContext,
    ContentProvenance,
    CorrectnessState,
    EvidenceEventProposal,
    GenerationTrace,
    Hint,
    HintLevel,
    InsufficientEvidenceOutcome,
    LearningSessionState,
    LessonStep,
    LessonStepContent,
    NextAction,
    ResponseResult,
    SessionCompletion,
    SessionStartRequest,
    SessionStartResult,
    SessionState,
    StepResult,
    StepStatus,
    StepType,
    TutorResponse,
    TutorTurn,
)
from app.tutor.state import decide_branch, state_for_step, transition
from app.tutor.steps import (
    StepAlreadyCompleted,
    StepGenerationFailed,
    generate_step_content,
)

logger = structlog.get_logger(__name__)

__all__ = [
    "StepAlreadyCompleted",
    "StepGenerationFailed",
    "answer_question",
    "complete_session",
    "current_step_content",
    "exit_session",
    "pause_session",
    "resume_session",
    "start_session",
    "submit_response",
]


def _trace(
    request_or_state,
    topic: ConfirmedTopicContext | None = None,
    evidence: TopicEvidence | None = None,
) -> GenerationTrace:
    """Everything needed to explain a generation after the fact.

    Reads from either a start request or a session state, because the same
    trace has to be produced before the session exists and after it does. The
    mission activity lives in different places on the two: on the request it is
    inside the Phase 4 activity, on the state it has been lifted to the top.
    """
    activity = getattr(request_or_state, "activity", None)
    return GenerationTrace(
        session_uuid=request_or_state.session_uuid,
        course_uuid=request_or_state.course_uuid,
        topic_uuid=getattr(request_or_state, "topic_uuid", None)
        or (topic.topic_uuid if topic else None),
        mission_activity_uuid=(
            getattr(request_or_state, "mission_activity_uuid", None)
            or (activity.mission_activity_uuid if activity else None)
        ),
        course_map_version=topic.course_map_version if topic else 0,
        source_snapshot=evidence.source_snapshot if evidence else "",
        retrieval_trace_id=evidence.trace_id if evidence else "",
    )


def _recent_turns(state: LearningSessionState, policy: PedagogyPolicy) -> list[str]:
    """The last few exchanges, and only those.

    Sending the whole transcript costs money linearly in session length and
    buys nothing: the lesson state is structured and small, and the useful
    conversational context is the last handful of turns.
    """
    limit = policy.memory.recent_turns
    return [f"{turn.role}: {turn.text}" for turn in state.turns[-limit:]]


def _summarise_turns(state: LearningSessionState, policy: PedagogyPolicy) -> None:
    """Roll older turns into a sentence and drop them.

    Keeps a long session's thread without carrying a transcript that grows
    without bound. The summary describes what was discussed, never what the
    student is like.
    """
    memory = policy.memory
    if len(state.turns) <= memory.summary_after_turns:
        return

    dropped = state.turns[: -memory.recent_turns]
    state.turns = state.turns[-memory.recent_turns :]
    asked = [t.text for t in dropped if t.role == "student"][:3]
    if asked:
        joined = "; ".join(" ".join(q.split())[:60] for q in asked)
        summary = f"Earlier the student asked about: {joined}."
        words = summary.split()
        if len(words) > memory.maximum_summary_words:
            summary = " ".join(words[: memory.maximum_summary_words]) + "..."
        state.conversation_summary = summary


# --- starting ---------------------------------------------------------------------


def start_session(
    request: SessionStartRequest,
    evidence: TopicEvidence,
    provider=None,
    policy: PedagogyPolicy | None = None,
) -> SessionStartResult:
    """Open a lesson, or explain honestly why one cannot be taught.

    The evidence gate runs before anything else. A session that cannot be
    grounded returns BLOCKED_INSUFFICIENT_EVIDENCE with the reason and the
    recovery actions - a successful response describing a real state of the
    course, not an error.
    """
    active = policy or get_policy()
    topic = request.topic

    state = LearningSessionState(
        session_uuid=request.session_uuid,
        student_uuid=request.student_uuid,
        course_uuid=request.course_uuid,
        topic_uuid=topic.topic_uuid,
        mission_activity_uuid=request.activity.mission_activity_uuid,
        session_type=request.session_type,
        source_scope=request.source_scope,
        integrity_context=request.integrity_context,
        state=SessionState.PLANNED,
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    trace = _trace(request, topic, evidence)

    blocked = blocked_outcome(
        evidence, topic.title, allow_supplementary=request.allow_supplementary
    )
    if blocked is not None:
        state.state = transition(
            state.state, SessionState.BLOCKED_INSUFFICIENT_EVIDENCE
        )
        logger.info(
            "tutor.session_blocked",
            session_uuid=str(request.session_uuid),
            reason=blocked.reason.value,
            support_status=blocked.support_status,
        )
        return SessionStartResult(
            session_state=state,
            blocked=blocked,
            trace=trace,
            warnings=list(evidence.warnings),
        )

    plan = plan_lesson(request, evidence, active)
    state.plan = plan
    state.state = transition(state.state, SessionState.STARTED)

    first = plan.first_pending()
    warnings = list(evidence.warnings) + plan_warnings(
        plan, request.activity.estimated_minutes
    )

    content: LessonStepContent | None = None
    if first is not None:
        content = generate_step_content(
            first,
            plan,
            topic,
            evidence,
            course_title=request.course_title,
            provider=provider,
            policy=active,
            integrity_context=request.integrity_context,
            trace_id=evidence.trace_id,
        )
        first.status = StepStatus.ACTIVE
        state.current_step_uuid = first.uuid
        state.record_for(first.uuid).status = StepStatus.ACTIVE
        state.state = transition(state.state, state_for_step(first.step_type))
        warnings.extend(content.validation_warnings)

    logger.info(
        "tutor.session_started",
        session_uuid=str(request.session_uuid),
        session_type=request.session_type.value,
        steps=len(plan.steps),
        objective_inferred=plan.learning_objective_is_ai_inferred,
    )
    return SessionStartResult(
        session_state=state,
        plan=plan,
        first_step=content,
        trace=trace,
        warnings=sorted(set(warnings)),
    )


def start_session_from_db(
    session: Session,
    request: SessionStartRequest,
    provider=None,
    policy: PedagogyPolicy | None = None,
) -> SessionStartResult:
    """Retrieve the evidence and start, in one call.

    Kept separate from `start_session` so the pedagogy can be exercised against
    known evidence without a database, which is how most of it is tested.
    """
    evidence = gather_topic_evidence(session, request.course_uuid, request.topic)
    return start_session(request, evidence, provider=provider, policy=policy)


# --- advancing --------------------------------------------------------------------


def current_step_content(
    state: LearningSessionState,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    course_title: str = "",
    provider=None,
    policy: PedagogyPolicy | None = None,
) -> StepResult:
    """Generate the step the session is currently on.

    Refuses to regenerate a completed step, which is what makes a refresh safe.
    """
    active = policy or get_policy()
    trace = _trace(state, topic, evidence)

    step = _active_step(state)
    if step is None:
        return StepResult(
            session_state=state,
            trace=trace,
            warnings=["no_pending_step"],
        )

    content = generate_step_content(
        step,
        state.plan,
        topic,
        evidence,
        course_title=course_title,
        provider=provider,
        policy=active,
        recent_turns=_recent_turns(state, active),
        conversation_summary=state.conversation_summary,
        integrity_context=state.integrity_context,
        trace_id=evidence.trace_id,
    )

    step.status = StepStatus.ACTIVE
    state.current_step_uuid = step.uuid
    state.record_for(step.uuid).status = StepStatus.ACTIVE
    state.state = transition(state.state, state_for_step(step.step_type))
    state.updated_at = datetime.now(UTC)

    return StepResult(
        session_state=state,
        content=content,
        trace=trace,
        warnings=content.validation_warnings,
    )


def advance_passive_step(
    state: LearningSessionState,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    course_title: str = "",
    provider=None,
    policy: PedagogyPolicy | None = None,
) -> StepResult:
    """Mark a read-only step done and move to the next one.

    Emits a view event with strength NONE. Pressing Continue is a completely
    normal thing to do and tells you nothing about whether anything was
    understood, so it produces a record of the session and no evidence about
    the student.
    """
    active = policy or get_policy()
    step = _active_step(state)
    trace = _trace(state, topic, evidence)

    if step is None:
        return StepResult(
            session_state=state, trace=trace, warnings=["no_pending_step"]
        )

    produced: list[EvidenceEventProposal] = [
        evidence_events.step_viewed_event(state, step)
    ]
    _complete_step(state, step)

    following = state.plan.first_pending() if state.plan else None
    if following is None:
        state.state = transition(state.state, SessionState.SUMMARY)
        return StepResult(
            session_state=state, evidence_events=produced, trace=trace
        )

    result = current_step_content(
        state, topic, evidence, course_title, provider, active
    )
    result.evidence_events = produced
    return result


# --- answering --------------------------------------------------------------------


def submit_response(
    state: LearningSessionState,
    answer: str,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    course_title: str = "",
    provider=None,
    policy: PedagogyPolicy | None = None,
) -> ResponseResult:
    """Judge an answer, decide what happens next, and record what it showed.

    One call rather than three, because it is one decision. Splitting the
    evaluation from the branch invites a caller to apply half of it, and the
    half usually dropped is the hint.
    """
    active = policy or get_policy()
    trace = _trace(state, topic, evidence)
    step = _active_step(state)

    if step is None or state.plan is None:
        raise ValueError("session has no active step to answer")

    record = state.record_for(step.uuid)
    interaction = _interaction_for(
        state, step, topic, evidence, course_title, provider, active
    )
    if interaction is None:
        raise ValueError("active step has no interaction to answer")

    record.attempts += 1
    evaluation = evaluate_answer(
        answer,
        interaction,
        step_uuid=step.uuid,
        attempt=record.attempts,
        hint_level=record.hint_level,
        topic_uuid=state.topic_uuid,
        policy=active,
    )

    state.turns.append(
        TutorTurn(
            role="student",
            text=answer,
            step_uuid=step.uuid,
            at=datetime.now(UTC),
        )
    )
    state.turns.append(
        TutorTurn(
            role="tutor",
            text=evaluation.feedback,
            step_uuid=step.uuid,
            at=datetime.now(UTC),
        )
    )
    _summarise_turns(state, active)

    for observation in evaluation.misconceptions:
        if observation.misconception_code not in record.misconception_codes:
            record.misconception_codes.append(observation.misconception_code)

    branch = decide_branch(evaluation, record, state.plan, step, state.state)

    produced: list[EvidenceEventProposal] = [
        evidence_events.response_event(
            state,
            step,
            evaluation,
            evidence,
            interaction.interaction_type,
            policy=active,
        )
    ]
    misconception_event = evidence_events.misconception_event(
        state, step, evaluation, evidence
    )
    if misconception_event is not None:
        produced.append(misconception_event)

    # An unmarked step - activation, where any answer is useful - produces no
    # correctness observation. Recording one would let "tell me what you
    # already know" count towards how well the session went.
    if evaluation.evaluator != "unmarked":
        record.last_correctness = evaluation.correctness_state
    hint: Hint | None = None
    next_content: LessonStepContent | None = None

    if branch.action in {BranchAction.CONTINUE, BranchAction.CLOSE}:
        record.independent = evaluation.is_independent
        _complete_step(state, step)
        state.state = branch.next_state
        if branch.next_step_uuid is not None:
            following = state.plan.step(branch.next_step_uuid)
            if following is not None:
                next_content = generate_step_content(
                    following,
                    state.plan,
                    topic,
                    evidence,
                    course_title=course_title,
                    provider=provider,
                    policy=active,
                    recent_turns=_recent_turns(state, active),
                    conversation_summary=state.conversation_summary,
                    integrity_context=state.integrity_context,
                    trace_id=evidence.trace_id,
                )
                following.status = StepStatus.ACTIVE
                state.current_step_uuid = following.uuid
                state.record_for(following.uuid).status = StepStatus.ACTIVE
    else:
        state.state = branch.next_state
        record.hint_level = HintLevel(
            max(int(record.hint_level), int(branch.hint_level))
        )
        if branch.action in {
            BranchAction.HINT,
            BranchAction.SIMPLER_EXAMPLE,
            BranchAction.PREREQUISITE_CHECK,
        }:
            hint = interaction.hint_at(record.hint_level) or interaction.hint_at(
                interaction.max_hint_level
            )
        if branch.action is BranchAction.MISCONCEPTION_REPAIR:
            next_content = _repair_step(
                state, step, topic, evidence, evaluation, course_title, provider, active
            )

    state.updated_at = datetime.now(UTC)

    logger.info(
        "tutor.response_submitted",
        session_uuid=str(state.session_uuid),
        correctness=evaluation.correctness_state.value,
        action=branch.action.value,
        attempt=record.attempts,
        hint_level=int(record.hint_level),
        events=len(produced),
    )
    return ResponseResult(
        session_state=state,
        evaluation=evaluation,
        branch=branch,
        next_content=next_content,
        hint=hint,
        evidence_events=produced,
        trace=trace,
    )


def _repair_step(
    state: LearningSessionState,
    step: LessonStep,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    evaluation,
    course_title: str,
    provider,
    policy: PedagogyPolicy,
) -> LessonStepContent | None:
    """A repair step inserted in response to a repeated misconception.

    Marked adaptive so it does not count against the original time budget: the
    plan was fitted to the student's slot, and a repair the session decided it
    needed is not a planning error.
    """
    if state.plan is None or not evaluation.misconceptions:
        return None

    inserted = LessonStep(
        step_type=StepType.MISCONCEPTION_REPAIR,
        sequence=step.sequence,
        objective=f"Correct one specific confusion about {topic.title}.",
        estimated_minutes=policy.timing.minutes_for(StepType.MISCONCEPTION_REPAIR),
        interaction_required=True,
        interaction_type=step.interaction_type,
        status=StepStatus.ACTIVE,
        is_adaptive=True,
    )
    state.plan.steps.append(inserted)
    state.current_step_uuid = inserted.uuid
    state.record_for(inserted.uuid).status = StepStatus.ACTIVE

    return generate_step_content(
        inserted,
        state.plan,
        topic,
        evidence,
        course_title=course_title,
        provider=provider,
        policy=policy,
        misconception=evaluation.misconceptions[0],
        integrity_context=state.integrity_context,
        trace_id=evidence.trace_id,
    )


# --- contextual questions ---------------------------------------------------------


def answer_question(
    session: Session,
    state: LearningSessionState,
    question: str,
    topic: ConfirmedTopicContext,
    course_title: str = "",
    objective: str = "",
    policy: PedagogyPolicy | None = None,
) -> TutorResponse:
    """Answer a free-form question without leaving the lesson.

    Retrieval is scoped to the session's course in SQL, so a question cannot
    reach another course's material however it is phrased.
    """
    active = policy or get_policy()
    evidence = gather_question_evidence(session, state.course_uuid, question)

    response = contextual_tutor.answer_in_session(
        question,
        state,
        evidence,
        topic_title=topic.title,
        course_title=course_title,
        objective=objective or (state.plan.learning_objective if state.plan else ""),
        trace=_trace(state, topic, evidence),
        policy=active,
    )

    state.turns.append(
        TutorTurn(
            role="student",
            text=question,
            step_uuid=state.current_step_uuid,
            at=datetime.now(UTC),
        )
    )
    state.turns.append(
        TutorTurn(
            role="tutor",
            text=response.answer,
            step_uuid=state.current_step_uuid,
            at=datetime.now(UTC),
        )
    )
    _summarise_turns(state, active)

    response.evidence_events = [
        evidence_events.tutor_exchange_event(
            state, state.current_step_uuid, response.provenance
        )
    ]
    return response


# --- lifecycle --------------------------------------------------------------------


def pause_session(state: LearningSessionState) -> LearningSessionState:
    """Stop where the student is, keeping everything they have done."""
    state.state = transition(state.state, SessionState.PAUSED)
    state.updated_at = datetime.now(UTC)
    logger.info(
        "tutor.session_paused",
        session_uuid=str(state.session_uuid),
        completed_steps=len(state.completed_step_uuids),
    )
    return state


def exit_session(state: LearningSessionState) -> LearningSessionState:
    """The student left mid-lesson.

    Distinct from a pause because the product may treat them differently, and
    identical in what it preserves: completed steps stay completed and the
    evidence they produced stays valid. Nothing meaningful a student did is
    thrown away because they ran out of time.
    """
    state.state = transition(state.state, SessionState.EXITED_PARTIAL)
    state.updated_at = datetime.now(UTC)
    return state


def resume_session(
    state: LearningSessionState,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    course_title: str = "",
    provider=None,
    policy: PedagogyPolicy | None = None,
) -> StepResult:
    """Pick up exactly where the student stopped.

    The step they were on is regenerated; every step before it is not. Their
    hint level, attempts and observed misconceptions arrive in the state and
    are used as they were, so a resumed question does not quietly become an
    easier one.
    """
    active = policy or get_policy()

    if state.plan is None:
        return StepResult(
            session_state=state,
            trace=_trace(state, topic, evidence),
            warnings=["no_plan_to_resume"],
        )

    resume_at = _active_step(state)
    if resume_at is None:
        state.state = transition(state.state, SessionState.SUMMARY)
        return StepResult(
            session_state=state,
            trace=_trace(state, topic, evidence),
            warnings=["all_steps_completed"],
        )

    state.state = transition(state.state, state_for_step(resume_at.step_type))
    result = current_step_content(
        state, topic, evidence, course_title, provider, active
    )

    logger.info(
        "tutor.session_resumed",
        session_uuid=str(state.session_uuid),
        resume_step=str(resume_at.uuid),
        completed_steps=len(state.completed_step_uuids),
        hints_used=state.hints_used,
    )
    return result


def complete_session(
    state: LearningSessionState,
    evidence: TopicEvidence | None = None,
    collected_events: list[EvidenceEventProposal] | None = None,
) -> SessionCompletion:
    """Close the session and report what happened.

    Carries no score. "You predicted the output without help, and LEFT JOIN is
    still shaky" is something a student can check against their own experience;
    a percentage after twenty minutes is not, and it is a mastery judgement
    this phase has no business making.

    A session the student did not finish returns `completed=false`,
    `partial=true` and the step to resume at. Everything they did stays.
    """
    plan = state.plan
    events = list(collected_events or [])

    total = len(plan.steps) if plan else 0
    done = len(state.completed_step_uuids)
    resume_at = _active_step(state)
    finished = plan is not None and resume_at is None

    interactions = [
        r
        for r in state.step_records
        if r.last_correctness is not None
    ]
    correct = [
        r for r in interactions if r.last_correctness is CorrectnessState.CORRECT
    ]
    independent = [r for r in interactions if r.independent]

    improved: list[str] = []
    uncertain: list[str] = []
    recommendations: list[str] = []

    for record in interactions:
        step = plan.step(record.step_uuid) if plan else None
        label = step.objective if step and step.objective else "this topic"
        if record.last_correctness is CorrectnessState.CORRECT:
            improved.append(f"{label} - {_how_it_went(record)}")
        else:
            uncertain.append(label)
        if record.misconception_codes:
            uncertain.append(
                "a specific confusion came up: "
                + ", ".join(record.misconception_codes)
            )
            recommendations.append("misconception_observed")

    if not interactions:
        # Nothing was answered, so nothing was shown about understanding. That
        # is worth saying rather than presenting a read-through as progress.
        uncertain.append(
            "nothing was answered in this session, so it shows what was read "
            "rather than what was understood"
        )

    if any(
        r.hint_level >= HintLevel.WORKED_STEP for r in state.step_records
    ) or len(correct) < len(interactions):
        recommendations.append("revisit_topic_recommended")
    if any(
        r.misconception_codes and r.last_correctness is not CorrectnessState.CORRECT
        for r in state.step_records
    ):
        recommendations.append("prerequisite_check_recommended")

    next_action = NextAction.CONTINUE_MISSION
    if not finished:
        next_action = NextAction.END_SESSION
    elif "prerequisite_check_recommended" in recommendations:
        next_action = NextAction.PREREQUISITE_REVIEW
    elif "revisit_topic_recommended" in recommendations:
        next_action = NextAction.REPEAT_TOPIC_LATER

    completion = SessionCompletion(
        session_uuid=state.session_uuid,
        objective=plan.learning_objective if plan else "",
        completed=finished,
        partial=not finished,
        resume_step_uuid=resume_at.uuid if resume_at else None,
        what_improved=improved,
        remaining_uncertainty=sorted(set(uncertain)),
        source_refs=evidence.citations() if evidence else [],
        evidence_events=events,
        recommended_next_action=next_action,
        recommendations=sorted(set(recommendations)),
        steps_total=total,
        steps_completed=done,
        interactions_attempted=len(interactions),
        interactions_correct=len(correct),
        independent_successes=len(independent),
        hints_used=state.hints_used,
        summary=_completion_summary(plan, improved, uncertain, finished),
    )

    if finished:
        state.state = transition(state.state, SessionState.SUMMARY)
        state.state = transition(state.state, SessionState.COMPLETED)
    elif state.state is not SessionState.EXITED_PARTIAL:
        state.state = transition(state.state, SessionState.EXITED_PARTIAL)
    state.updated_at = datetime.now(UTC)

    logger.info(
        "tutor.session_completed",
        session_uuid=str(state.session_uuid),
        completed=finished,
        steps_completed=done,
        steps_total=total,
        interactions=len(interactions),
        independent=len(independent),
        hints_used=state.hints_used,
    )
    return completion


def _how_it_went(record) -> str:
    """How a correct answer was arrived at, in the student's own terms.

    The distinction is what makes the summary worth reading. "Answered without
    help" and "answered after two hints" are different things to have done, and
    a summary that reported both as correct would tell the student less than
    they already know.
    """
    hints = int(record.hint_level)
    if record.independent:
        return "answered first time, without help"
    if hints == 0:
        return f"answered on attempt {record.attempts}"
    if hints == 1:
        return "answered after one hint"
    return f"answered after {hints} hints"


def _completion_summary(
    plan, improved: list[str], uncertain: list[str], finished: bool
) -> str:
    """One paragraph, specific about the work and silent about the person."""
    objective = plan.learning_objective if plan else "this topic"
    opening = (
        f"You worked through: {objective}"
        if finished
        else f"You made a start on: {objective}"
    )
    middle = (
        f" {len(improved)} thing(s) went well." if improved else ""
    )
    closing = (
        f" Still open: {uncertain[0]}." if uncertain else " Nothing was left open."
    )
    return opening + middle + closing


# --- internals --------------------------------------------------------------------


def _active_step(state: LearningSessionState) -> LessonStep | None:
    """The step the session is on: the current one, or the next pending one."""
    if state.plan is None:
        return None
    if state.current_step_uuid is not None:
        current = state.plan.step(state.current_step_uuid)
        if current is not None and current.status is not StepStatus.COMPLETED:
            return current
    return state.plan.first_pending()


def _complete_step(state: LearningSessionState, step: LessonStep) -> None:
    step.status = StepStatus.COMPLETED
    record = state.record_for(step.uuid)
    record.status = StepStatus.COMPLETED
    record.completed_at = datetime.now(UTC)


def _interaction_for(
    state: LearningSessionState,
    step: LessonStep,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    course_title: str,
    provider,
    policy: PedagogyPolicy,
):
    """The question the student is answering.

    Rebuilt from the same evidence rather than stored, because it is a pure
    function of the step and the sources. That keeps the session state small
    enough to send on every request, and it is what makes the rubric stable:
    the same step over the same material produces the same question.
    """
    content = generate_step_content(
        step,
        state.plan,
        topic,
        evidence,
        course_title=course_title,
        provider=provider,
        policy=policy,
        integrity_context=state.integrity_context,
        trace_id=evidence.trace_id,
    )
    return content.interaction


def fail_session(
    state: LearningSessionState, reason: str = ""
) -> tuple[LearningSessionState, InsufficientEvidenceOutcome | None]:
    """Record a generation failure without losing the session.

    FAILED is recoverable back into the step the student had reached. Nothing
    they completed is touched, because their progress lives in the state
    Laravel holds and was never in this service to lose.
    """
    state.state = transition(state.state, SessionState.FAILED)
    state.updated_at = datetime.now(UTC)
    logger.warning(
        "tutor.session_failed",
        session_uuid=str(state.session_uuid),
        reason=reason,
        completed_steps=len(state.completed_step_uuids),
    )
    return state, None


def provenance_of(content: LessonStepContent | None) -> ContentProvenance:
    """The label on a piece of content, for callers recording evidence."""
    return content.provenance if content else ContentProvenance.INSUFFICIENT_EVIDENCE
