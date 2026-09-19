"""What exam preparation is made of.

Phase 9 closes the loop: revision mode, mock exams and an evidence-based
estimate of how prepared a student is. One sentence governs all of it:

    **Readiness is an evidence-based estimate. It is not a predicted grade.**

Nothing here may output "you will pass", "you will score 78%" or anything else
that reads as a forecast of a real result. What it may say is what the evidence
currently supports, how confident that is, and what is missing.

**This phase orchestrates; it does not reimplement.** Retrieval is Phase 2,
course scope is Phase 3, scheduling is Phase 4, revision assets are Phase 6,
questions and marking are Phase 7, mastery is Phase 8. Phase 9 arranges them for
an exam and adds only what none of them owns: the exam horizon, the mock
blueprint, and the readiness estimate.

Two deliberate non-duplications:

- **Adaptation signals reuse Phase 8's `AdaptationSignal` and `SignalType`**,
  extended rather than forked. Phase 4 consumes one signal vocabulary.
- **Mock attempts reuse Phase 7's `AttemptSnapshot`.** A mock is a quiz with a
  timer and a wider blueprint, not a second attempt engine.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.assessments.schemas import (
    AssessmentType,
    QuestionType,
    QuizBlueprint,
)
from app.mastery.schemas import AdaptationSignal, Confidence, MasteryState, SignalType

__all__ = [
    "READINESS_POLICY_VERSION",
    "AdaptationSignal",
    "ErrorPattern",
    "ExamHorizon",
    "ExamReadinessSnapshot",
    "MockAttemptSnapshot",
    "MockExamBlueprint",
    "MockMode",
    "MockResult",
    "ReadinessComponents",
    "ReadinessReason",
    "ReadinessState",
    "RevisionPolicy",
    "RevisionStage",
    "RiskFactor",
    "SignalType",
    "TopicRisk",
]

READINESS_POLICY_VERSION = "1.0.0"
COMPONENT_WEIGHT_VERSION = "1.0.0"
READINESS_CONFIDENCE_VERSION = "1.0.0"
MOCK_BLUEPRINT_VERSION = "1.0.0"


class RevisionStage(str, Enum):
    """Where a course sits relative to its assessment.

    The stage changes what kind of work is worth doing, never how much: Phase 4
    still owns the student's time. A stage is an emphasis, not a schedule.
    """

    NORMAL = "normal"
    REVISION = "revision"
    FINAL_PREPARATION = "final_preparation"
    # The assessment has been and gone. No future preparation is produced for
    # it, and the history stays readable.
    PAST = "past"


class MockMode(str, Enum):
    """How a mock is taken, which changes what its evidence is worth.

    A guided mock with hints and a timed independent one are different
    demonstrations, and Phase 8 has to be able to tell them apart. Treating them
    identically is how assisted practice starts to look like exam performance.
    """

    TIMED = "timed"
    UNTIMED = "untimed"
    GUIDED = "guided"

    @property
    def is_simulation(self) -> bool:
        """Whether this mode is meant to resemble sitting the real thing."""
        return self is not MockMode.GUIDED

    @property
    def allows_hints(self) -> bool:
        return self is MockMode.GUIDED


class ReadinessState(str, Enum):
    """How prepared the evidence says a student currently is.

    Deliberately different words from `MasteryState`. Mastery is about one
    topic; readiness is about a whole course against a date, and reusing the
    vocabulary would invite reading one as the other.
    """

    NOT_ENOUGH_EVIDENCE = "not_enough_evidence"
    LIMITED = "limited"
    DEVELOPING = "developing"
    MODERATE = "moderate"
    STRONG = "strong"

    @property
    def rank(self) -> int:
        return {
            "not_enough_evidence": 0,
            "limited": 1,
            "developing": 2,
            "moderate": 3,
            "strong": 4,
        }[self.value]


class RiskFactor(str, Enum):
    """Why a topic is worth revision time.

    Several usually apply at once, and that is the point: a topic that is both
    weakly evidenced and a prerequisite a week before the exam is a different
    proposition from one that is merely weak.
    """

    MASTERY_GAP = "mastery_gap"
    LOW_CONFIDENCE = "low_confidence"
    ASSESSMENT_PROXIMITY = "assessment_proximity"
    SOURCE_COVERAGE_GAP = "source_coverage_gap"
    UNRESOLVED_MISCONCEPTION = "unresolved_misconception"
    RETRIEVAL_OVERDUE = "retrieval_overdue"
    PREREQUISITE_RISK = "prerequisite_risk"
    CUMULATIVE_PRACTICE_GAP = "cumulative_practice_gap"
    RECENT_FAILURE = "recent_failure"
    MOCK_WEAKNESS = "mock_weakness"
    NEVER_ASSESSED = "never_assessed"
    STRONG_TOPIC = "strong_topic"


class ReadinessReason(str, Enum):
    """Why a readiness estimate is what it is.

    Produced by deterministic checks over the evidence. A model may later turn
    them into a sentence; it may never decide which ones apply, because then
    the explanation and the estimate could disagree and only one is visible.
    """

    # Supporting
    BROAD_TOPIC_COVERAGE = "broad_topic_coverage"
    MOST_TOPICS_SECURE = "most_topics_secure"
    RECENT_RETRIEVAL = "recent_retrieval"
    INDEPENDENT_PERFORMANCE = "independent_performance"
    CUMULATIVE_PRACTICE_DONE = "cumulative_practice_done"
    MOCK_EVIDENCE_GOOD = "mock_evidence_good"

    # Limiting
    SOURCE_COVERAGE_INCOMPLETE = "source_coverage_incomplete"
    TOPICS_NEVER_ASSESSED = "topics_never_assessed"
    WEAK_TOPICS_REMAIN = "weak_topics_remain"
    EVIDENCE_STALE = "evidence_stale"
    HINT_DEPENDENT = "hint_dependent"
    NO_CUMULATIVE_PRACTICE = "no_cumulative_practice"
    NO_MOCK_EVIDENCE = "no_mock_evidence"
    MOCK_SCOPE_PARTIAL = "mock_scope_partial"
    UNRESOLVED_MISCONCEPTIONS = "unresolved_misconceptions"
    NOT_ENOUGH_EVIDENCE = "not_enough_evidence"
    EVIDENCE_INVALIDATED = "evidence_invalidated"


class ExamHorizon(BaseModel):
    """How far away the assessment is, computed from dates and nothing else.

    Timezone-aware and deterministic. No model is asked how many days remain -
    that is arithmetic, and a model would occasionally get it wrong in a way
    nobody would catch until a student was told to cram for the wrong week.
    """

    model_config = ConfigDict(frozen=True)

    assessment_uuid: UUID | None = None
    title: str = ""
    on_date: date | None = None
    as_of: date | None = None
    # Negative once the date has passed. None when no date is known, which is a
    # supported state: revision can still be requested, just without urgency.
    days_remaining: int | None = None
    stage: RevisionStage = RevisionStage.NORMAL
    weight: float | None = None

    @property
    def has_date(self) -> bool:
        return self.on_date is not None

    @property
    def is_past(self) -> bool:
        return self.days_remaining is not None and self.days_remaining < 0


class TopicRisk(BaseModel):
    """One topic, and how much it is worth spending revision time on.

    `score` orders topics against each other; it is not a judgement of the
    student. A high score means "this is where the time is best spent", which is
    as often about missing evidence as about weak performance.
    """

    model_config = ConfigDict(frozen=True)

    topic_uuid: UUID
    title: str = ""
    score: float = 0.0
    factors: list[RiskFactor] = Field(default_factory=list)
    mastery_state: MasteryState = MasteryState.NOT_ENOUGH_EVIDENCE
    mastery_confidence: Confidence = Confidence.LOW
    days_since_retrieval: float | None = None
    unresolved_misconceptions: list[str] = Field(default_factory=list)
    # True when the material cannot teach this topic. Nothing can be practised
    # into existence, so this outranks every other kind of risk.
    coverage_blocked: bool = False
    # True when the student has never been assessed on it at all, which needs
    # evidence rather than repair.
    never_assessed: bool = False

    @property
    def is_high_risk(self) -> bool:
        return self.score >= 0.6 or self.coverage_blocked


class RevisionPolicy(BaseModel):
    """What kind of work this course needs, offered to Phase 4.

    Contains no schedule, no durations and no ordering by day. Phase 4 owns the
    student's time, knows what else is competing for it, and is the only thing
    that can say what fits today.
    """

    course_uuid: UUID
    student_uuid: UUID
    horizon: ExamHorizon
    stage: RevisionStage = RevisionStage.NORMAL
    # True when the student asked for revision rather than the date implying it.
    student_initiated: bool = False

    high_risk_topics: list[TopicRisk] = Field(default_factory=list)
    strong_topics: list[TopicRisk] = Field(default_factory=list)
    retrieval_targets: list[UUID] = Field(default_factory=list)
    cumulative_practice_targets: list[UUID] = Field(default_factory=list)
    # Topics in scope that no material teaches. The answer is more material,
    # not more practice, and saying so is the only honest response.
    coverage_blocks: list[UUID] = Field(default_factory=list)
    # Confirmed topics never taught yet, kept apart from revision: first-time
    # coverage and revision are different work and must not be conflated.
    first_time_coverage: list[UUID] = Field(default_factory=list)

    mock_eligible: bool = False
    mock_ineligible_reason: str = ""
    signals: list[AdaptationSignal] = Field(default_factory=list)
    policy_version: str = READINESS_POLICY_VERSION


class MockExamBlueprint(BaseModel):
    """The composition a mock was asked for, before any question exists.

    Deliberately built and validated before generation: arithmetic about marks,
    counts and durations is cheap to get right here and expensive to discover
    wrong after paying to generate fifty questions.

    A mock simulates the breadth of a course, so topic weights follow the
    confirmed map and the available evidence - **not** the student's weakest
    areas. Targeted weakness practice is valuable and belongs outside the mock;
    a mock made only of a student's worst topics simulates nothing.
    """

    uuid: UUID = Field(default_factory=uuid4)
    course_uuid: UUID
    student_uuid: UUID
    assessment_uuid: UUID | None = None

    topic_uuids: list[UUID] = Field(default_factory=list)
    topic_weights: dict[str, float] = Field(default_factory=dict)
    question_count: int = 0
    duration_minutes: int | None = None
    marks_total: float = 0.0
    mode: MockMode = MockMode.TIMED

    allowed_question_types: list[QuestionType] = Field(default_factory=list)
    difficulty_distribution: dict[str, int] = Field(default_factory=dict)
    skill_distribution: dict[str, int] = Field(default_factory=dict)

    # The share of the confirmed course map this mock can actually reach. Below
    # 1.0 the mock is a partial simulation and must be presented as one.
    scope_coverage: float = 0.0
    covered_topic_uuids: list[UUID] = Field(default_factory=list)
    uncovered_topic_uuids: list[UUID] = Field(default_factory=list)
    reduced_scope: bool = False

    source_snapshot: str = ""
    course_map_version: int = 0
    blueprint_version: str = MOCK_BLUEPRINT_VERSION
    generated_at: datetime | None = None
    warnings: list[str] = Field(default_factory=list)

    def to_quiz_blueprint(self) -> QuizBlueprint:
        """The Phase 7 blueprint this asks generation for.

        A mock is a quiz with a wider scope and a timer, so question generation
        is Phase 7's job and reaches it through Phase 7's own type.
        """
        return QuizBlueprint(
            assessment_type=AssessmentType.MOCK_EXAM,
            question_count=self.question_count,
            allowed_question_types=list(self.allowed_question_types),
            topic_uuids=list(self.topic_uuids),
        )


class MockEligibility(BaseModel):
    """Whether a meaningful mock can be built at all."""

    model_config = ConfigDict(frozen=True)

    eligible: bool = False
    reason: str = ""
    confirmed_topic_coverage: float = 0.0
    covered_topic_uuids: list[UUID] = Field(default_factory=list)
    missing_topic_uuids: list[UUID] = Field(default_factory=list)
    confidence: Confidence = Confidence.LOW
    # True when a mock is possible over the covered part only, which the student
    # may choose with the limitation stated.
    reduced_scope_available: bool = False


class MockAttemptSnapshot(BaseModel):
    """A mock in progress, frozen at the moment it started.

    Wraps Phase 7's `AttemptSnapshot` rather than replacing it: the question
    order, option order and replay guard are the same mechanism, and a second
    one would be a second place to get idempotency wrong.

    What this adds is the timing policy and the mode, because neither belongs
    to an ordinary quiz.
    """

    mock_uuid: UUID = Field(default_factory=uuid4)
    blueprint_uuid: UUID
    attempt_uuid: UUID
    student_uuid: UUID
    course_uuid: UUID
    assessment_uuid: UUID | None = None

    mode: MockMode = MockMode.TIMED
    duration_seconds: int | None = None
    started_at: datetime | None = None
    submitted_at: datetime | None = None
    # Wall clock from `started_at`, server-authoritative. A connection drop does
    # not stop the clock, and the policy is stated rather than discovered.
    paused_seconds: int = 0

    # Explicit accommodations only. Nothing here is inferred from behaviour.
    extra_time_seconds: int = 0
    hints_permitted: bool = False

    question_count: int = 0
    marks_total: float = 0.0
    scope_coverage: float = 0.0
    source_snapshot: str = ""

    @property
    def effective_duration_seconds(self) -> int | None:
        if self.duration_seconds is None:
            return None
        return self.duration_seconds + self.extra_time_seconds


class ErrorPattern(BaseModel):
    """Something the answers show, stated as a property of the answers.

    Never a property of the person. "Several application questions were missed
    while the recall questions were correct" is a finding about a pattern;
    "careless" and "unmotivated" are guesses about somebody's mind that this
    product has no standing to make and no evidence for.
    """

    model_config = ConfigDict(frozen=True)

    code: str
    description: str = ""
    topic_uuids: list[UUID] = Field(default_factory=list)
    occurrences: int = 0
    confidence: Confidence = Confidence.LOW


class TopicMockPerformance(BaseModel):
    """How one topic went inside a mock."""

    model_config = ConfigDict(frozen=True)

    topic_uuid: UUID | None = None
    title: str = ""
    questions: int = 0
    correct: int = 0
    raw_score: float = 0.0
    max_score: float = 0.0


class MockResult(BaseModel):
    """What a finished mock showed.

    A mock is one source of evidence about current preparation. It is never a
    prediction of a real result, and nothing on this model may be presented as
    one.
    """

    mock_uuid: UUID
    attempt_uuid: UUID
    student_uuid: UUID
    course_uuid: UUID
    mode: MockMode = MockMode.TIMED

    raw_score: float = 0.0
    max_score: float = 0.0
    question_count: int = 0
    valid_question_count: int = 0
    invalidated_question_count: int = 0
    ungraded_question_count: int = 0

    topic_performance: list[TopicMockPerformance] = Field(default_factory=list)
    difficulty_performance: dict[str, float] = Field(default_factory=dict)
    skill_performance: dict[str, float] = Field(default_factory=dict)
    error_patterns: list[ErrorPattern] = Field(default_factory=list)
    misconception_codes: list[str] = Field(default_factory=list)

    scope_coverage: float = 0.0
    hint_count: int = 0
    independent: bool = True
    duration_seconds: int | None = None
    completed_at: datetime | None = None
    signals: list[AdaptationSignal] = Field(default_factory=list)

    @property
    def percentage(self) -> int | None:
        """Share of the marks available on this mock, or nothing.

        Withheld when no valid question was marked. Presented as what it is -
        a score on this practice paper - and never as an expected result.
        """
        if not self.max_score or not self.valid_question_count:
            return None
        return round(self.raw_score / self.max_score * 100)


class ReadinessComponents(BaseModel):
    """The eight things readiness is made of, each 0-1.

    Kept separate rather than summed away, because "readiness is Moderate" is
    not actionable and "Transactions has never been assessed" is. A student
    asking what to do next needs the components, not the total.
    """

    model_config = ConfigDict(frozen=True)

    source_coverage: float = 0.0
    mastery: float = 0.0
    recency: float = 0.0
    independence: float = 0.0
    cumulative_practice: float = 0.0
    mock_performance: float = 0.0
    evidence_quality: float = 0.0
    # Share of confirmed topics carrying enough evidence to say anything about.
    # Deliberately distinct from source coverage: material can teach a topic
    # thoroughly while the student has never been asked about it.
    evidence_coverage: float = 0.0


class MissingEvidence(BaseModel):
    """Something the estimate would be better for having.

    Reported explicitly rather than folded into a lower number. One figure
    hides uncertainty; a list of what is missing is the thing a student can act
    on.
    """

    model_config = ConfigDict(frozen=True)

    topic_uuid: UUID | None = None
    title: str = ""
    kind: str = ""
    detail: str = ""


class ExamReadinessSnapshot(BaseModel):
    """How prepared the evidence says a student is, for one course.

    Derived state. The evidence is the record; this is what it currently
    implies, and it must be reproducible from the same inputs, the same policy
    version and the same timestamps.

    **Not a predicted grade.** `display_score` is a share of the evidence this
    system has gathered, not an expected mark, and it is withheld entirely when
    the evidence is too thin to support any number.
    """

    uuid: UUID = Field(default_factory=uuid4)
    student_uuid: UUID
    course_uuid: UUID
    course_title: str = ""
    assessment_uuid: UUID | None = None

    state: ReadinessState = ReadinessState.NOT_ENOUGH_EVIDENCE
    internal_score: float | None = None
    display_score: int | None = None
    confidence: Confidence = Confidence.LOW

    components: ReadinessComponents = Field(default_factory=ReadinessComponents)
    horizon: ExamHorizon | None = None

    high_risk_topics: list[TopicRisk] = Field(default_factory=list)
    strong_topic_uuids: list[UUID] = Field(default_factory=list)
    missing_evidence: list[MissingEvidence] = Field(default_factory=list)

    supporting_reasons: list[ReadinessReason] = Field(default_factory=list)
    limiting_reasons: list[ReadinessReason] = Field(default_factory=list)
    summary: str = ""

    topics_considered: int = 0
    mocks_considered: int = 0
    computed_at: datetime | None = None
    readiness_policy_version: str = READINESS_POLICY_VERSION
    component_weight_version: str = COMPONENT_WEIGHT_VERSION
    confidence_policy_version: str = READINESS_CONFIDENCE_VERSION
    evidence_snapshot_hash: str = ""


class ReadinessChangeEvent(BaseModel):
    """A change in readiness worth telling somebody about.

    Emitted only on a material move. Readiness that shifted by a point because
    a day passed is not news, and a display that flickered daily would teach
    everyone to ignore it.
    """

    model_config = ConfigDict(frozen=True)

    student_uuid: UUID
    course_uuid: UUID
    assessment_uuid: UUID | None = None
    previous_state: ReadinessState
    new_state: ReadinessState
    previous_confidence: Confidence
    new_confidence: Confidence
    change_kinds: list[str] = Field(default_factory=list)
    reasons: list[ReadinessReason] = Field(default_factory=list)
    occurred_at: datetime | None = None
    readiness_policy_version: str = READINESS_POLICY_VERSION


class PreparationPlan(BaseModel):
    """What Phase 9 suggests, and what it costs, offered to Phase 4.

    `estimated_minutes` is an estimate of the work suggested, never an
    instruction. Where it exceeds what the student has, `capacity_shortfall`
    says so and Phase 4 decides what to drop - which is the only place that
    decision can honestly be made.
    """

    course_uuid: UUID
    student_uuid: UUID
    stage: RevisionStage = RevisionStage.NORMAL
    horizon: ExamHorizon | None = None
    signals: list[AdaptationSignal] = Field(default_factory=list)
    estimated_minutes: int = 0
    available_minutes: int | None = None
    capacity_shortfall: bool = False
    note: str = ""
