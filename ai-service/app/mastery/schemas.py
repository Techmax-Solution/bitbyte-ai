"""What the mastery model is made of."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.assessments.schemas import (
    Difficulty,
    EvidenceValidity,
    QualityConfidence,
    SkillType,
)

# Reused, never redefined. Phase 4 declares these and consumes them.
from app.planning.schemas import MasteryState
from app.tutor.schemas import (
    CorrectnessState,
    EvidenceSource,
    HintLevel,
    LearningEvidenceType,
)

__all__ = [
    "MASTERY_POLICY_VERSION",
    "AdaptationSignal",
    "Confidence",
    "CourseMasterySummary",
    "EvidenceContribution",
    "EvidenceSummary",
    "LearningEvidence",
    "MasteryChangeEvent",
    "MasteryExplanation",
    "MasteryState",
    "MisconceptionRecord",
    "MisconceptionStatus",
    "ReasonCode",
    "SignalType",
    "SubskillMastery",
    "TopicMasterySnapshot",
]

# Stored per snapshot: "why was I Secure in March" needs March's rules.
MASTERY_POLICY_VERSION = "1.0.0"
WEIGHT_CONFIG_VERSION = "1.0.0"
RECENCY_POLICY_VERSION = "1.0.0"
CONFIDENCE_POLICY_VERSION = "1.0.0"


class Confidence(str, Enum):
    """How much the estimate should be trusted."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @property
    def rank(self) -> int:
        return {"low": 0, "medium": 1, "high": 2}[self.value]


class MisconceptionStatus(str, Enum):
    """Where a specific confusion stands."""

    OBSERVED = "observed"
    REPEATED = "repeated"
    REPAIRING = "repairing"
    RESOLVED = "resolved"
    UNCERTAIN = "uncertain"


class SignalType(str, Enum):
    """What Phase 8 asks Phase 4 to consider."""

    TEACH_FOUNDATION = "teach_foundation"
    PREREQUISITE_REVIEW = "prerequisite_review"
    TARGETED_PRACTICE = "targeted_practice"
    MISCONCEPTION_REPAIR = "misconception_repair"
    INCREASE_DIFFICULTY = "increase_difficulty"
    SCHEDULE_DELAYED_RETRIEVAL = "schedule_delayed_retrieval"
    REDUCE_REPETITION = "reduce_repetition"
    CUMULATIVE_REVIEW = "cumulative_review"
    NEEDS_MORE_EVIDENCE = "needs_more_evidence"
    SOURCE_COVERAGE_BLOCK = "source_coverage_block"
    STRONG_TOPIC_DEPRIORITIZE = "strong_topic_deprioritize"
    TRANSFER_PRACTICE = "transfer_practice"
    SIMPLER_EXPLANATION = "simpler_explanation"
    TOPIC_RETENTION_RISK = "topic_retention_risk"

    # Phase 9. Added here rather than given a second enum: Phase 4 consumes one
    # signal vocabulary, and a parallel one would mean two things to teach it.
    PROTECT_TOPIC = "protect_topic"
    LIGHT_REVIEW = "light_review"
    MIXED_PRACTICE = "mixed_practice"
    REVISION_NOTE = "revision_note"
    TIMED_PRACTICE = "timed_practice"
    MOCK_EXAM = "mock_exam"
    POST_MOCK_REPAIR = "post_mock_repair"
    COVERAGE_RECOVERY = "coverage_recovery"


class ReasonCode(str, Enum):
    """Why a mastery estimate is what it is."""

    # Upward
    RECENT_INDEPENDENT_SUCCESS = "recent_independent_success"
    APPLICATION_SUCCESS = "application_success"
    DELAYED_RETRIEVAL_SUCCESS = "delayed_retrieval_success"
    REPEATED_SUCCESS_OVER_TIME = "repeated_success_over_time"
    VARIED_EVIDENCE = "varied_evidence"
    MISCONCEPTION_RESOLVED = "misconception_resolved"
    HARDER_QUESTIONS_ANSWERED = "harder_questions_answered"

    # Downward
    RECENT_WEAK_EVIDENCE = "recent_weak_evidence"
    REPEATED_RECENT_FAILURE = "repeated_recent_failure"
    UNRESOLVED_MISCONCEPTION = "unresolved_misconception"
    EVIDENCE_AGED = "evidence_aged"
    EVIDENCE_INVALIDATED = "evidence_invalidated"

    # Limiting: why a state cannot rise, not why to think less of the student.
    NOT_ENOUGH_EVIDENCE = "not_enough_evidence"
    LOW_EVIDENCE_VARIETY = "low_evidence_variety"
    NO_APPLICATION_EVIDENCE = "no_application_evidence"
    NO_DELAYED_RETRIEVAL = "no_delayed_retrieval"
    HINT_DEPENDENT_SUCCESS = "hint_dependent_success"
    SUBSKILL_COVERAGE_INCOMPLETE = "subskill_coverage_incomplete"
    SCOPE_EXPANDED = "scope_expanded"
    LOW_SOURCE_QUALITY = "low_source_quality"
    LOW_QUESTION_QUALITY = "low_question_quality"
    SAME_SESSION_ONLY = "same_session_only"


class LearningEvidence(BaseModel):
    """One observation, normalised for the mastery arithmetic."""

    model_config = ConfigDict(frozen=True)

    uuid: UUID = Field(default_factory=uuid4)
    source_event_uuid: UUID

    student_uuid: UUID
    course_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    # Without it, "Strong on INNER JOIN, nothing on LEFT JOIN" averages to neither.
    subskill: str = ""

    evidence_type: LearningEvidenceType
    evidence_source: EvidenceSource
    skill_type: SkillType = SkillType.RECALL
    question_type: str = ""
    difficulty: Difficulty = Difficulty.MEDIUM

    correctness: CorrectnessState = CorrectnessState.NOT_ANSWERED
    score: float | None = None
    max_score: float | None = None

    hint_level: HintLevel = HintLevel.NONE
    attempt_number: int = 1

    misconception_codes: list[str] = Field(default_factory=list)

    # Tapping a card twice in one sitting vs remembering it a week later.
    retrieval_delay_hours: float | None = None
    same_session_repeat: bool = False

    source_quality: str = "high"
    question_quality: QualityConfidence = QualityConfidence.MEDIUM
    validity: EvidenceValidity = EvidenceValidity.VALID
    # Kept identifiable rather than dropped, so a policy change can include it.
    is_supplementary: bool = False

    occurred_at: datetime
    source_metadata: dict[str, str] = Field(default_factory=dict)

    @property
    def normalized_accuracy(self) -> float | None:
        """How right the answer was, from 0 to 1."""
        if self.correctness in {
            CorrectnessState.NOT_ANSWERED,
            CorrectnessState.UNCLEAR,
        }:
            return None
        if self.score is not None and self.max_score:
            return max(0.0, min(1.0, self.score / self.max_score))
        return {
            CorrectnessState.CORRECT: 1.0,
            CorrectnessState.PARTIALLY_CORRECT: 0.5,
            CorrectnessState.INCORRECT: 0.0,
        }[self.correctness]

    @property
    def is_independent(self) -> bool:
        return self.hint_level is HintLevel.NONE and self.attempt_number <= 1

    @property
    def is_delayed_retrieval(self) -> bool:
        """Recalled after a real gap, rather than moments after seeing it."""
        return (
            not self.same_session_repeat
            and self.retrieval_delay_hours is not None
            and self.retrieval_delay_hours >= 20.0
        )

    @property
    def carries_information(self) -> bool:
        """Whether this observation says anything about understanding at all."""
        return self.normalized_accuracy is not None


class EvidenceContribution(BaseModel):
    """What one piece of evidence was worth, and why."""

    model_config = ConfigDict(frozen=True)

    evidence_uuid: UUID
    source_event_uuid: UUID
    accuracy: float
    weight: float
    excluded: bool = False
    exclusion_reason: str = ""

    validity_factor: float = 1.0
    source_factor: float = 1.0
    quality_factor: float = 1.0
    difficulty_factor: float = 1.0
    skill_factor: float = 1.0
    independence_factor: float = 1.0
    recency_factor: float = 1.0
    retrieval_factor: float = 1.0


class SubskillMastery(BaseModel):
    """How one part of a topic stands."""

    model_config = ConfigDict(frozen=True)

    name: str
    state: MasteryState = MasteryState.NOT_ENOUGH_EVIDENCE
    score: float | None = None
    confidence: Confidence = Confidence.LOW
    evidence_count: int = 0
    effective_weight: float = 0.0


class MisconceptionRecord(BaseModel):
    """One specific confusion, tracked over time."""

    model_config = ConfigDict(frozen=True)

    code: str
    status: MisconceptionStatus = MisconceptionStatus.OBSERVED
    observation_count: int = 0
    # What moves a misconception towards resolved.
    clearing_count: int = 0
    first_observed_at: datetime | None = None
    last_observed_at: datetime | None = None
    resolved_at: datetime | None = None
    topic_uuid: UUID | None = None
    subskill: str = ""

    @property
    def is_unresolved(self) -> bool:
        return self.status in {
            MisconceptionStatus.OBSERVED,
            MisconceptionStatus.REPEATED,
            MisconceptionStatus.REPAIRING,
        }


class EvidenceSummary(BaseModel):
    """What the estimate was built from, in terms a student could read."""

    model_config = ConfigDict(frozen=True)

    total_events: int = 0
    valid_events: int = 0
    disputed_events: int = 0
    invalid_events: int = 0
    excluded_events: int = 0

    recent_events: int = 0
    independent_successes: int = 0
    hinted_successes: int = 0
    application_events: int = 0
    delayed_retrieval_events: int = 0
    same_session_events: int = 0
    failures: int = 0
    recent_failures: int = 0

    distinct_sources: int = 0
    distinct_skill_types: int = 0
    distinct_question_types: int = 0
    distinct_days: int = 0

    effective_weight: float = 0.0


class TopicMasterySnapshot(BaseModel):
    """The estimate for one topic, derived from evidence."""

    uuid: UUID = Field(default_factory=uuid4)
    student_uuid: UUID
    course_uuid: UUID | None = None
    topic_uuid: UUID
    topic_title: str = ""

    state: MasteryState = MasteryState.NOT_ENOUGH_EVIDENCE
    # Internal, 0-1. Absent until there is enough evidence to justify a number.
    internal_score: float | None = None
    confidence: Confidence = Confidence.LOW

    subskills: list[SubskillMastery] = Field(default_factory=list)
    # Why a topic with one well-evidenced corner does not become Strong.
    uncovered_subskills: list[str] = Field(default_factory=list)

    evidence_summary: EvidenceSummary = Field(default_factory=EvidenceSummary)
    misconceptions: list[MisconceptionRecord] = Field(default_factory=list)
    reason_codes: list[ReasonCode] = Field(default_factory=list)

    last_assessed_at: datetime | None = None
    last_success_at: datetime | None = None
    computed_at: datetime | None = None

    mastery_policy_version: str = MASTERY_POLICY_VERSION
    weight_config_version: str = WEIGHT_CONFIG_VERSION
    recency_policy_version: str = RECENCY_POLICY_VERSION
    confidence_policy_version: str = CONFIDENCE_POLICY_VERSION
    # Lets a rebuild tell "the model changed" from "the evidence changed".
    evidence_snapshot_hash: str = ""

    # Per-event audit, so a disputed estimate can be traced to what produced it.
    contributions: list[EvidenceContribution] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)

    # Clamped into the state's band so the number and the words agree, and
    # withheld entirely where there is not enough evidence. Never 0%.
    display_score: int | None = None

    @property
    def unresolved_misconceptions(self) -> list[MisconceptionRecord]:
        return [m for m in self.misconceptions if m.is_unresolved]


class AdaptationSignal(BaseModel):
    """A recommendation to Phase 4, which remains free to ignore it."""

    model_config = ConfigDict(frozen=True)

    signal_type: SignalType
    topic_uuid: UUID
    # Usually not the topic that triggered the signal.
    target_topic_uuid: UUID | None = None
    subskills: list[str] = Field(default_factory=list)
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    # 0-1, for a planner choosing between signals under a fixed budget.
    urgency: float = 0.5
    misconception_codes: list[str] = Field(default_factory=list)
    note: str = ""


class MasteryChangeEvent(BaseModel):
    """A material change worth telling Phase 4 and the student about."""

    model_config = ConfigDict(frozen=True)

    student_uuid: UUID
    course_uuid: UUID | None = None
    topic_uuid: UUID

    previous_state: MasteryState
    new_state: MasteryState
    previous_confidence: Confidence
    new_confidence: Confidence
    previous_score: float | None = None
    new_score: float | None = None

    reason_codes: list[ReasonCode] = Field(default_factory=list)
    change_kinds: list[str] = Field(default_factory=list)
    occurred_at: datetime | None = None
    mastery_policy_version: str = MASTERY_POLICY_VERSION


class MasteryExplanation(BaseModel):
    """Why the estimate changed, in structured form."""

    model_config = ConfigDict(frozen=True)

    topic_uuid: UUID
    topic_title: str = ""
    previous_state: MasteryState | None = None
    new_state: MasteryState = MasteryState.NOT_ENOUGH_EVIDENCE
    confidence: Confidence = Confidence.LOW
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    contributing_factors: list[str] = Field(default_factory=list)
    limiting_factors: list[str] = Field(default_factory=list)
    summary: str = ""


class CourseMasterySummary(BaseModel):
    """How a course stands overall."""

    model_config = ConfigDict(frozen=True)

    course_uuid: UUID
    course_title: str = ""

    not_enough_evidence_count: int = 0
    emerging_count: int = 0
    developing_count: int = 0
    secure_count: int = 0
    strong_count: int = 0

    topics_needing_attention: list[UUID] = Field(default_factory=list)
    topics_without_evidence: list[UUID] = Field(default_factory=list)
    unresolved_misconception_count: int = 0

    overall_confidence: Confidence = Confidence.LOW
    # Describes how much is known rather than implying a grade.
    evidence_coverage: float = 0.0
    mastery_policy_version: str = MASTERY_POLICY_VERSION

    @property
    def topic_count(self) -> int:
        return (
            self.not_enough_evidence_count
            + self.emerging_count
            + self.developing_count
            + self.secure_count
            + self.strong_count
        )
