"""Assessment endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.deps import require_internal_auth
from app.assessments import bank
from app.assessments import events as event_ops
from app.assessments.attempt import (
    build_result,
    may_reveal_feedback,
    redact,
    resume,
    start_attempt,
)
from app.assessments.attempt import submit_answer as mark_answer
from app.assessments.generation import default_blueprint, generate_from_db
from app.assessments.schemas import (
    AnswerSubmission,
    AttemptSnapshot,
    EvaluationOutcome,
    InvalidationOutcome,
    InvalidationRequest,
    Question,
    QuestionEvaluation,
    QuestionReport,
    QuestionRevalidationRequest,
    Quiz,
    QuizGenerationRequest,
    QuizGenerationResult,
    QuizResult,
    ReportOutcome,
    RevalidationResult,
)
from app.core.database import session_scope
from app.tutor.evidence import gather_topic_evidence
from app.tutor.schemas import ConfirmedTopicContext

router = APIRouter(prefix="/assessments", tags=["assessments"])


class StartAttemptRequest(BaseModel):
    """Begin an attempt and freeze the quiz for it."""

    quiz: Quiz
    student_uuid: UUID | None = None
    attempt_uuid: UUID | None = None
    shuffle: bool = True
    correlation_id: str | None = None


class AttemptQuestionsRequest(BaseModel):
    """Ask for the questions as the student may see them."""

    snapshot: AttemptSnapshot
    questions: list[Question] = Field(default_factory=list)
    attempt_submitted: bool = False


class AttemptQuestionsResponse(BaseModel):
    questions: list[Question] = Field(default_factory=list)
    feedback_visible: bool = False


class SubmitAnswerRequest(BaseModel):
    snapshot: AttemptSnapshot
    question: Question
    submission: AnswerSubmission
    correlation_id: str | None = None


class SubmitAnswerResponse(BaseModel):
    snapshot: AttemptSnapshot
    outcome: EvaluationOutcome


class ResumeRequest(BaseModel):
    snapshot: AttemptSnapshot


class ResumeResponse(BaseModel):
    snapshot: AttemptSnapshot
    remaining_question_uuids: list[UUID] = Field(default_factory=list)
    answered_count: int = 0


class CompleteRequest(BaseModel):
    snapshot: AttemptSnapshot
    quiz: Quiz
    evaluations: list[QuestionEvaluation] = Field(default_factory=list)
    evidence_events: list = Field(default_factory=list)
    invalidated_question_uuids: list[UUID] = Field(default_factory=list)
    correlation_id: str | None = None


class ReportRequest(BaseModel):
    report: QuestionReport
    question: Question


class InvalidateRequest(BaseModel):
    request: InvalidationRequest
    question: Question


class BlueprintResponse(BaseModel):
    blueprint: dict


@router.post("/quizzes/generate", dependencies=[Depends(require_internal_auth)])
async def generate(request: QuizGenerationRequest) -> QuizGenerationResult:
    """Build a quiz from confirmed topics."""
    with session_scope() as db:
        return generate_from_db(db, request)


@router.post("/quizzes/blueprint", dependencies=[Depends(require_internal_auth)])
async def blueprint(request: QuizGenerationRequest) -> BlueprintResponse:
    """The composition a quiz of this kind would be asked for."""
    plan = request.blueprint or default_blueprint(
        request.assessment_type, request.topics
    )
    return BlueprintResponse(blueprint=plan.model_dump(mode="json"))


@router.post("/attempts/start", dependencies=[Depends(require_internal_auth)])
async def start(request: StartAttemptRequest) -> AttemptSnapshot:
    """Freeze a quiz for one student."""
    return start_attempt(
        request.quiz,
        student_uuid=request.student_uuid,
        attempt_uuid=request.attempt_uuid,
        shuffle=request.shuffle,
    )


@router.post("/attempts/questions", dependencies=[Depends(require_internal_auth)])
async def attempt_questions(
    request: AttemptQuestionsRequest,
) -> AttemptQuestionsResponse:
    """The questions as the student may see them right now."""
    visible = may_reveal_feedback(request.snapshot, request.attempt_submitted)
    return AttemptQuestionsResponse(
        questions=[
            redact(question, request.snapshot, revealed=visible)
            for question in request.questions
        ],
        feedback_visible=visible,
    )


@router.post("/attempts/answers", dependencies=[Depends(require_internal_auth)])
async def submit_answer(request: SubmitAnswerRequest) -> SubmitAnswerResponse:
    """Mark one answer."""
    snapshot, outcome = mark_answer(
        request.snapshot, request.question, request.submission
    )
    return SubmitAnswerResponse(snapshot=snapshot, outcome=outcome)


@router.post("/attempts/resume", dependencies=[Depends(require_internal_auth)])
async def resume_attempt(request: ResumeRequest) -> ResumeResponse:
    """Pick up an interrupted attempt."""
    snapshot, remaining = resume(request.snapshot)
    return ResumeResponse(
        snapshot=snapshot,
        remaining_question_uuids=remaining,
        answered_count=len(snapshot.answered_question_uuids),
    )


@router.post("/attempts/complete", dependencies=[Depends(require_internal_auth)])
async def complete(request: CompleteRequest) -> QuizResult:
    """Assemble the result of a finished attempt."""
    return build_result(
        request.snapshot,
        request.quiz,
        request.evaluations,
        evidence_events=request.evidence_events,
        invalidated_question_uuids=request.invalidated_question_uuids,
    )


@router.post("/questions/report", dependencies=[Depends(require_internal_auth)])
async def report_question(request: ReportRequest) -> ReportOutcome:
    """Record that a student disputes a question."""
    return event_ops.apply_report(request.report, request.question)


@router.post("/questions/invalidate", dependencies=[Depends(require_internal_auth)])
async def invalidate_question(request: InvalidateRequest) -> InvalidationOutcome:
    """Confirm a question is broken."""
    return event_ops.invalidate(request.request, request.question)


@router.post("/questions/revalidate", dependencies=[Depends(require_internal_auth)])
async def revalidate_questions(
    request: QuestionRevalidationRequest,
) -> RevalidationResult:
    """Re-check a topic's questions against the material as it stands now."""
    context = ConfirmedTopicContext(
        topic_uuid=request.topic.topic_uuid,
        title=request.topic.title,
        coverage_status=request.topic.coverage_status,
        scope_status=request.topic.scope_status,
        important_concepts=request.topic.important_concepts,
    )
    with session_scope() as db:
        evidence = gather_topic_evidence(db, request.course_uuid, context)
    return bank.revalidate(request, evidence)


@router.get("/policy", dependencies=[Depends(require_internal_auth)])
async def policy() -> dict:
    """The assessment policy and validator versions in force."""
    from app.assessments.policy import get_policy
    from app.assessments.schemas import (
        ASSESSMENT_POLICY_VERSION,
        EVALUATOR_VERSION,
        GENERATION_VERSION,
        VALIDATOR_VERSION,
    )

    active = get_policy()
    return {
        "assessment_policy_version": ASSESSMENT_POLICY_VERSION,
        "generation_version": GENERATION_VERSION,
        "validator_version": VALIDATOR_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "minimum_answer_support": active.quality.minimum_answer_support,
        "maximum_answer_leakage": active.quality.maximum_answer_leakage,
        "minimum_source_reliability": active.quality.minimum_source_reliability,
        "allow_partial_credit": active.scoring.allow_partial_credit,
        "critical_error_forfeits_credit": (
            active.scoring.critical_error_forfeits_credit
        ),
        "minimum_evaluation_confidence": (
            active.scoring.minimum_evaluation_confidence
        ),
        "default_counts": dict(active.blueprint.default_counts),
        "feedback_defaults": dict(active.blueprint.feedback_defaults),
    }
