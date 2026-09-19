"""Tutor endpoints."""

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
    """The session, plus the confirmed topic it is teaching."""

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
    """A student's complaint about generated content."""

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
    """Turn generation faults into structured, retryable errors."""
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
    """Open a guided lesson for one planned mission activity."""
    with session_scope() as db:
        return _guard(
            lambda: tutor_session.start_session_from_db(db, request)
        )


@router.post("/sessions/step", dependencies=[Depends(require_internal_auth)])
async def current_step(request: SessionContextRequest) -> StepResult:
    """Generate the step the session is currently on."""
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
    """Mark a read-only step done and move on."""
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
    """Judge an answer and decide what happens next."""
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
    """Answer a free-form question inside the lesson."""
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
    """Pick up at the step the student stopped on."""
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
    """Close the session and report what happened."""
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
