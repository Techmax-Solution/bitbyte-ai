"""Exam preparation endpoints.

Internal only: Laravel calls these, the frontend never does.

Every route is a pure function of its request. Mastery snapshots, mock results
and the confirmed map arrive in the call; nothing is stored here, because all of
it is Laravel's and a second copy would be a second truth.

Two boundaries this surface exists to keep.

**Nothing here produces a schedule.** `/policy` and `/plan` return signals and an
estimate of what they would cost. Phase 4 owns the student's time, knows what
else is competing for it, and is the only thing that can say what fits today.
There is deliberately no endpoint that returns a mission.

**Nothing here predicts a grade.** `/readiness` reports what the evidence
supports and what is missing from it. It cannot know the paper or the marking,
and no response may read as a forecast of a real result.
"""

from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.deps import require_internal_auth
from app.assessments.schemas import (
    AnswerSubmission,
    AttemptSnapshot,
    Question,
    QuestionEvaluation,
    QuestionType,
)
from app.mastery.schemas import TopicMasterySnapshot
from app.revision import analysis
from app.revision import blueprint as blueprint_module
from app.revision import mock as mock_module
from app.revision.policy import get_policy
from app.revision.schemas import (
    READINESS_POLICY_VERSION,
    ExamReadinessSnapshot,
    MockAttemptSnapshot,
    MockEligibility,
    MockExamBlueprint,
    MockMode,
    MockResult,
    PreparationPlan,
    RevisionPolicy,
)
from app.revision.service import (
    CourseExamContext,
    preparation_plan,
    readiness,
    revision_policy,
)

router = APIRouter(prefix="/revision", tags=["revision"])


class PolicyRequest(BaseModel):
    context: CourseExamContext
    snapshots: list[TopicMasterySnapshot] = Field(default_factory=list)
    mock_results: list[MockResult] = Field(default_factory=list)
    correlation_id: str | None = None


class PlanRequest(PolicyRequest):
    available_minutes: int | None = None


class ReadinessRequest(PolicyRequest):
    previous_snapshot: ExamReadinessSnapshot | None = None


class MockBlueprintRequest(BaseModel):
    """Compose a mock, or explain why one cannot be composed."""

    course_uuid: UUID
    student_uuid: UUID
    topic_uuids: list[UUID] = Field(default_factory=list)
    coverage_by_topic: dict[UUID, str] = Field(default_factory=dict)
    assessment_uuid: UUID | None = None
    topic_weights: dict[UUID, float] | None = None
    question_count: int | None = None
    duration_minutes: int | None = None
    mode: MockMode = MockMode.TIMED
    allowed_question_types: list[QuestionType] | None = None
    marks_per_question: float = 1.0
    # A partial simulation is only built when it is explicitly accepted.
    # Proceeding by default would hand somebody a reduced mock without saying so.
    accept_reduced_scope: bool = False
    course_map_version: int = 0
    source_snapshot: str = ""


class MockBlueprintResponse(BaseModel):
    blueprint: MockExamBlueprint | None = None
    eligibility: MockEligibility
    problems: list[str] = Field(default_factory=list)


class MockStartRequest(BaseModel):
    blueprint: MockExamBlueprint
    questions: list[Question] = Field(default_factory=list)
    # Explicit accommodations only. Nothing is inferred about anybody.
    extra_time_seconds: int = 0
    hints_permitted: bool | None = None


class MockStartResponse(BaseModel):
    mock: MockAttemptSnapshot
    attempt: AttemptSnapshot
    remaining_seconds: int | None = None


class MockAnswerRequest(BaseModel):
    mock: MockAttemptSnapshot
    attempt: AttemptSnapshot
    question: Question
    submission: AnswerSubmission


class MockAnswerResponse(BaseModel):
    attempt: AttemptSnapshot
    duplicate: bool = False
    remaining_seconds: int | None = None
    # Deliberately absent: no correctness, no explanation, no expected answer.
    # A simulation that reported as it went would be a quiz.
    recorded: bool = True


class MockResumeRequest(BaseModel):
    mock: MockAttemptSnapshot
    attempt: AttemptSnapshot


class MockResumeResponse(BaseModel):
    mock: MockAttemptSnapshot
    remaining_question_uuids: list[UUID] = Field(default_factory=list)
    remaining_seconds: int | None = None
    expired: bool = False


class MockSubmitRequest(BaseModel):
    mock: MockAttemptSnapshot
    attempt: AttemptSnapshot
    questions: list[Question] = Field(default_factory=list)
    evaluations: list[QuestionEvaluation] = Field(default_factory=list)
    invalidated_question_uuids: list[UUID] = Field(default_factory=list)


@router.post("/policy", dependencies=[Depends(require_internal_auth)])
async def get_revision_policy(request: PolicyRequest) -> RevisionPolicy:
    """What kind of preparation this course needs.

    Signals, not a schedule. An assessment that has already happened returns the
    `past` stage and no preparation, and a topic no material teaches returns a
    coverage block rather than practice nothing can support.
    """
    return revision_policy(
        request.context, request.snapshots, request.mock_results
    )


@router.post("/plan", dependencies=[Depends(require_internal_auth)])
async def get_preparation_plan(request: PlanRequest) -> PreparationPlan:
    """The suggested work, and whether it fits the time available.

    `capacity_shortfall` is a fact to report, not a plan to trim. Phase 4
    decides what to drop, because it is the only thing that knows what else the
    student has on.
    """
    policy = revision_policy(
        request.context, request.snapshots, request.mock_results
    )
    return preparation_plan(
        policy,
        available_minutes=(
            request.available_minutes or request.context.available_minutes
        ),
    )


@router.post("/readiness", dependencies=[Depends(require_internal_auth)])
async def calculate_readiness(request: ReadinessRequest) -> ExamReadinessSnapshot:
    """How prepared the evidence says the student is.

    An estimate over the evidence gathered, never a predicted grade. Where the
    evidence is too thin, the state is `not_enough_evidence` and no percentage
    is returned - a number there would be a claim nothing supports.
    """
    return readiness(
        request.context,
        request.snapshots,
        request.mock_results,
        previous=request.previous_snapshot,
    )


@router.post("/mocks/blueprint", dependencies=[Depends(require_internal_auth)])
async def build_mock_blueprint(
    request: MockBlueprintRequest,
) -> MockBlueprintResponse:
    """Compose a mock exam before any question is generated.

    Arithmetic about marks, counts and durations is settled here because it is
    cheap now and expensive after paying to generate fifty questions. A course
    with too little usable material returns no blueprint and says which topics
    are missing.
    """
    blueprint, eligibility = blueprint_module.build(
        course_uuid=request.course_uuid,
        student_uuid=request.student_uuid,
        topic_uuids=request.topic_uuids,
        coverage_by_topic=request.coverage_by_topic,
        assessment_uuid=request.assessment_uuid,
        topic_weights=request.topic_weights,
        question_count=request.question_count,
        duration_minutes=request.duration_minutes,
        mode=request.mode,
        allowed_question_types=request.allowed_question_types,
        marks_per_question=request.marks_per_question,
        accept_reduced_scope=request.accept_reduced_scope,
        course_map_version=request.course_map_version,
        source_snapshot=request.source_snapshot,
    )
    problems = blueprint_module.validate(blueprint) if blueprint else []
    return MockBlueprintResponse(
        blueprint=blueprint, eligibility=eligibility, problems=problems
    )


@router.post("/mocks/start", dependencies=[Depends(require_internal_auth)])
async def start_mock(request: MockStartRequest) -> MockStartResponse:
    """Freeze a mock and start its clock.

    Both snapshots come back and both must be sent on every later call. The
    timer is server-authoritative wall clock from this moment: a dropped
    connection does not stop it, which is the policy stated up front rather than
    discovered during an exam.
    """
    mock, attempt = mock_module.start(
        request.blueprint,
        request.questions,
        extra_time_seconds=request.extra_time_seconds,
        hints_permitted=request.hints_permitted,
    )
    return MockStartResponse(
        mock=mock,
        attempt=attempt,
        remaining_seconds=mock_module.remaining_seconds(mock),
    )


@router.post("/mocks/questions", dependencies=[Depends(require_internal_auth)])
async def mock_questions(request: MockResumeRequest) -> dict:
    """The questions as the student may see them during the mock.

    Everything that reveals an answer is stripped. A mock that shipped its key
    to the network tab would not be a simulation of anything.
    """
    return {
        "remaining_question_uuids": [
            str(u) for u in request.attempt.remaining_question_uuids
        ],
        "remaining_seconds": mock_module.remaining_seconds(request.mock),
        "expired": mock_module.is_expired(request.mock),
    }


@router.post("/mocks/answers", dependencies=[Depends(require_internal_auth)])
async def answer_mock_question(request: MockAnswerRequest) -> MockAnswerResponse:
    """Record one answer during a mock.

    Marked immediately and reported to nobody until submission. Idempotent on
    the submission uuid, so a retry after a dropped connection is recognised
    rather than counted twice.
    """
    attempt, outcome = mock_module.submit_answer(
        request.mock, request.attempt, request.question, request.submission
    )
    return MockAnswerResponse(
        attempt=attempt,
        duplicate=outcome.duplicate,
        remaining_seconds=mock_module.remaining_seconds(request.mock),
    )


@router.post("/mocks/resume", dependencies=[Depends(require_internal_auth)])
async def resume_mock(request: MockResumeRequest) -> MockResumeResponse:
    """Pick up an interrupted mock.

    Answers already given are kept and the question order is unchanged. The
    clock is not rewound - it has been running, which is the only policy that
    is not exploitable.
    """
    mock, remaining, seconds = mock_module.resume(request.mock, request.attempt)
    return MockResumeResponse(
        mock=mock,
        remaining_question_uuids=remaining,
        remaining_seconds=seconds,
        expired=mock_module.is_expired(mock),
    )


@router.post("/mocks/submit", dependencies=[Depends(require_internal_auth)])
async def submit_mock(request: MockSubmitRequest) -> MockResult:
    """Close a mock and report what it showed.

    One observation about current preparation, with its scope stated. Never a
    prediction of a real result. Invalidated questions are excluded from the
    score rather than marked wrong.
    """
    finished = mock_module.finish(request.mock)
    return analysis.analyse(
        finished,
        request.questions,
        request.evaluations,
        invalidated_question_uuids=request.invalidated_question_uuids,
    )


@router.get("/policy/config", dependencies=[Depends(require_internal_auth)])
async def policy_config() -> dict:
    """The preparation and readiness rules in force.

    Returned so an estimate recorded last term stays explainable against the
    rules that produced it rather than the rules in force when it is questioned.
    """
    active = get_policy()
    return {
        "readiness_policy_version": READINESS_POLICY_VERSION,
        "component_weight_version": active.component_weight_version,
        "confidence_policy_version": active.confidence_policy_version,
        "blueprint_version": active.blueprint_version,
        "revision_starts_days": active.horizon.revision_starts_days,
        "final_preparation_starts_days": (
            active.horizon.final_preparation_starts_days
        ),
        "readiness_states": [
            "not_enough_evidence", "limited", "developing", "moderate", "strong"
        ],
        "thresholds": {
            "limited_enter": active.thresholds.limited_enter,
            "developing_enter": active.thresholds.developing_enter,
            "moderate_enter": active.thresholds.moderate_enter,
            "strong_enter": active.thresholds.strong_enter,
        },
        "component_weights": {
            "source_coverage": active.weights.source_coverage,
            "evidence_coverage": active.weights.evidence_coverage,
            "mastery": active.weights.mastery,
            "recency": active.weights.recency,
            "independence": active.weights.independence,
            "cumulative_practice": active.weights.cumulative_practice,
            "mock_performance": active.weights.mock_performance,
            "evidence_quality": active.weights.evidence_quality,
        },
        "mock_minimum_scope_coverage": active.mock.minimum_scope_coverage,
        "mock_minimum_viable_coverage": active.mock.minimum_viable_coverage,
        "mock_maximum_topic_share": active.mock.maximum_topic_share,
    }
