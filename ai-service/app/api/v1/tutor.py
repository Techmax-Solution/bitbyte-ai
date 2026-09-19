"""Tutor endpoints.

Internal only: Laravel calls these, the frontend never does.

These are **synchronous**, unlike the job-based routes for document processing
and course maps. A student waiting for the next line of a lesson cannot wait
for a queue round trip, and a tutor reply that arrives by callback is not a
tutor. The work behind each call is one retrieval and one bounded generation,
which is the right latency budget for a request/response endpoint.

Session state travels in every request and comes back in every response. The
service stores nothing: Laravel owns the session, the progress, the answers and
the completion, exactly as it owns the planning snapshot in Phase 4. A caller
should persist `session_state` from each response and send it back on the next
call, which is all that pause, resume and recovery from a dropped connection
require.

Insufficient evidence returns 200 with `blocked` populated. It is a correct
product outcome describing a real state of somebody's course, not a failure,
and modelling it as an error would push callers toward retrying or hiding it.
"""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.api.deps import require_internal_auth
from app.core.database import session_scope
from app.tutor import quick_actions as actions
from app.tutor import session as tutor_session
from app.tutor.evidence import gather_topic_evidence
from app.tutor.schemas import (
    ConfirmedTopicContext,
    IssueReport,
    LearningSessionState,
    QuickAction,
    ReportCategory,
    ResponseResult,
    SessionCompletion,
    SessionStartRequest,
    SessionStartResult,
    StepResult,
    TutorResponse,
)
from app.tutor.steps import StepAlreadyCompleted, StepGenerationFailed

router = APIRouter(prefix="/tutor", tags=["tutor"])


class SessionContextRequest(BaseModel):
    """The session, plus the confirmed topic it is teaching.

    The topic is sent rather than looked up for the same reason the planning
    snapshot is: the confirmed map is Laravel's, and a lesson built from this
    service's own idea of the topic would ignore every edit the student made
    to it.
    """

    session_state: LearningSessionState
    topic: ConfirmedTopicContext
    course_title: str = ""
    correlation_id: str | None = None


class AnswerRequest(SessionContextRequest):
    answer: str = Field(max_length=8000)


class AskRequest(SessionContextRequest):
    question: str = Field(min_length=1, max_length=2000)


class QuickActionRequest(SessionContextRequest):
    action: QuickAction
    step_uuid: UUID | None = None


class CompleteRequest(SessionContextRequest):
    pass


class ReportRequest(BaseModel):
    """A student's complaint about generated content.

    Laravel owns the report record. What comes back is the trace context needed
    to investigate it, because a report about a wrong explanation is unusable
    without knowing which sources, prompt version and model produced it.
    """

    session_state: LearningSessionState
    category: ReportCategory
    step_uuid: UUID | None = None
    note: str = Field(default="", max_length=2000)
    correlation_id: str | None = None


class SessionStateResponse(BaseModel):
    session_state: LearningSessionState


def _evidence(request: SessionContextRequest):
    """Retrieve and judge this topic's material, scoped to the course."""
    with session_scope() as db:
        return gather_topic_evidence(
            db, request.session_state.course_uuid, request.topic
        )


def _guard(call):
    """Turn generation faults into structured, retryable errors.

    A provider outage is a 503 with a retryable code, never a lost session: the
    state is Laravel's and was never held here, so the same request succeeds
    once the provider returns.
    """
    try:
        return call()
    except StepAlreadyCompleted as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "step_already_completed", "step_uuid": str(exc)},
        ) from exc
    except StepGenerationFailed as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": exc.code,
                "detail": exc.detail,
                "retryable": exc.retryable,
            },
        ) from exc


@router.post("/sessions/start", dependencies=[Depends(require_internal_auth)])
async def start(request: SessionStartRequest) -> SessionStartResult:
    """Open a guided lesson for one planned mission activity.

    A topic the uploaded materials cannot teach returns 200 with `blocked`
    naming the reason and the recovery actions. That is the honest outcome, and
    generating the lesson anyway from general knowledge is the failure every
    phase before this one exists to prevent.
    """
    with session_scope() as db:
        return _guard(
            lambda: tutor_session.start_session_from_db(db, request)
        )


@router.post("/sessions/step", dependencies=[Depends(require_internal_auth)])
async def current_step(request: SessionContextRequest) -> StepResult:
    """Generate the step the session is currently on.

    Safe to call again after a refresh: a completed step is never regenerated,
    so what the student already answered cannot change underneath them.
    """
    evidence = _evidence(request)
    return _guard(
        lambda: tutor_session.current_step_content(
            request.session_state,
            request.topic,
            evidence,
            course_title=request.course_title,
        )
    )


@router.post("/sessions/continue", dependencies=[Depends(require_internal_auth)])
async def continue_step(request: SessionContextRequest) -> StepResult:
    """Mark a read-only step done and move on.

    The evidence event this produces carries strength `none`. Reading an
    explanation and pressing Continue is a normal thing to do and says nothing
    about whether it was understood.
    """
    evidence = _evidence(request)
    return _guard(
        lambda: tutor_session.advance_passive_step(
            request.session_state,
            request.topic,
            evidence,
            course_title=request.course_title,
        )
    )


@router.post("/sessions/respond", dependencies=[Depends(require_internal_auth)])
async def respond(request: AnswerRequest) -> ResponseResult:
    """Judge an answer and decide what happens next.

    Returns the evaluation, the branch, any hint earned, the next content and
    the evidence the exchange produced - one decision in one response, because
    a caller applying half of it usually drops the hint.
    """
    evidence = _evidence(request)
    try:
        return _guard(
            lambda: tutor_session.submit_response(
                request.session_state,
                request.answer,
                request.topic,
                evidence,
                course_title=request.course_title,
            )
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "no_active_interaction", "detail": str(exc)},
        ) from exc


@router.post("/sessions/ask", dependencies=[Depends(require_internal_auth)])
async def ask(request: AskRequest) -> TutorResponse:
    """Answer a free-form question inside the lesson.

    The response echoes `course_uuid` and `topic_uuid` from the session so a
    caller can assert they did not move. A question never changes what the
    student is studying, and stating the context in the reply makes that
    checkable rather than assumed.
    """
    with session_scope() as db:
        return tutor_session.answer_question(
            db,
            request.session_state,
            request.question,
            request.topic,
            course_title=request.course_title,
        )


@router.post("/sessions/quick-action", dependencies=[Depends(require_internal_auth)])
async def quick_action(request: QuickActionRequest):
    """Run one of the tutor buttons against the current step."""
    if request.action is QuickAction.ASK_AI:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "use_ask_endpoint", "detail": "ask_ai needs a question"},
        )

    evidence = _evidence(request)
    state = request.session_state
    content = _guard(
        lambda: tutor_session.current_step_content(
            state, request.topic, evidence, course_title=request.course_title
        )
    ).content

    if content is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "no_active_step"},
        )

    return actions.run(request.action, content, request.topic, evidence, state)


@router.post("/sessions/pause", dependencies=[Depends(require_internal_auth)])
async def pause(request: SessionContextRequest) -> SessionStateResponse:
    """Stop where the student is, keeping everything they have done."""
    return SessionStateResponse(
        session_state=tutor_session.pause_session(request.session_state)
    )


@router.post("/sessions/exit", dependencies=[Depends(require_internal_auth)])
async def exit_partial(request: SessionContextRequest) -> SessionStateResponse:
    """The student left mid-lesson. Completed work stays completed."""
    return SessionStateResponse(
        session_state=tutor_session.exit_session(request.session_state)
    )


@router.post("/sessions/resume", dependencies=[Depends(require_internal_auth)])
async def resume(request: SessionContextRequest) -> StepResult:
    """Pick up at the step the student stopped on.

    Earlier steps are not regenerated, and the hint level and attempt count
    they had reached are carried through, so a resumed question does not
    quietly become an easier one.
    """
    evidence = _evidence(request)
    return _guard(
        lambda: tutor_session.resume_session(
            request.session_state,
            request.topic,
            evidence,
            course_title=request.course_title,
        )
    )


@router.post("/sessions/complete", dependencies=[Depends(require_internal_auth)])
async def complete(request: CompleteRequest) -> SessionCompletion:
    """Close the session and report what happened.

    No mastery, no score. Laravel updates the mission activity from this;
    Phase 8 draws conclusions from the evidence events.
    """
    evidence = _evidence(request)
    return tutor_session.complete_session(request.session_state, evidence)


@router.post("/sessions/report", dependencies=[Depends(require_internal_auth)])
async def report_issue(request: ReportRequest) -> IssueReport:
    """Acknowledge a report and return the context needed to investigate it."""
    state = request.session_state
    plan = state.plan
    return IssueReport(
        session_uuid=state.session_uuid,
        step_uuid=request.step_uuid or state.current_step_uuid,
        category=request.category,
        note=request.note,
        trace=None
        if plan is None
        else _trace_from_plan(state, plan),
    )


def _trace_from_plan(state: LearningSessionState, plan):
    from app.tutor.schemas import GenerationTrace

    return GenerationTrace(
        session_uuid=state.session_uuid,
        course_uuid=state.course_uuid,
        topic_uuid=state.topic_uuid,
        mission_activity_uuid=state.mission_activity_uuid,
        course_map_version=plan.generated_from_course_map_version,
        source_snapshot=plan.source_snapshot,
        retrieval_trace_id=plan.retrieval_trace_id,
        prompt_version=plan.prompt_version,
        pedagogy_version=plan.pedagogy_version,
        lesson_plan_version=plan.lesson_plan_version,
        model_version=plan.model_version,
    )
