"""What the mastery model is made of.

Phase 8 turns valid learning evidence into an explainable estimate of what a
student currently understands. Everything here is shaped by one sentence:

    **Mastery is earned through evidence.**

Uploading a file, reading a page, scrolling, spending time, clicking Continue,
generating flashcards - none of these are evidence of understanding, and none of
them may move a mastery estimate. Only a demonstrated response can.

Three deliberate non-duplications, because the specification asks for them and
because each would otherwise be a second source of truth:

- **`MasteryState` is imported from Phase 4**, not redefined. The planner
  already declares the five states and already accepts them on its
  `TopicSnapshot`. A parallel enum here would mean two vocabularies that drift.
- **The evidence stream is Phase 5's `EvidenceEventProposal`**, extended by
  Phases 6 and 7. Phase 8 normalises it into `LearningEvidence` for its own
  arithmetic without becoming a second store: the events remain Laravel's
  records, and normalising is a read.
- **`SkillType`, `Difficulty`, `EvidenceValidity` and `QualityConfidence` come
  from Phase 7.** Phase 8 weighs them; it does not re-describe them.

And one thing this module is careful never to become: **mastery is not a
grade.** It is an estimate of topic understanding from the evidence available.
It is not a predicted exam score, not an ability label, and not a permanent
judgement. Nothing here may produce "you are an 82% student".
"""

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

# Bumped whenever a weight, a threshold or the shape of the calculation changes.
# Stored on every snapshot so a mastery estimate from last term stays
# explainable after the model is retuned: "why was I Secure in March" has to be
# answerable against the rules that were in force in March.
MASTERY_POLICY_VERSION = "1.0.0"
WEIGHT_CONFIG_VERSION = "1.0.0"
RECENCY_POLICY_VERSION = "1.0.0"
CONFIDENCE_POLICY_VERSION = "1.0.0"


class Confidence(str, Enum):
    """How much the estimate should be trusted.

    A separate axis from mastery, and the separation is the point. One correct
    answer to a hard question is a promising *signal* and a poor *basis*: the
    state might reasonably be Developing while confidence stays Low. Collapsing
    the two produces a system that is either confidently wrong about new
    students or permanently unsure about well-evidenced ones.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @property
    def rank(self) -> int:
        return {"low": 0, "medium": 1, "high": 2}[self.value]


class MisconceptionStatus(str, Enum):
    """Where a specific confusion stands.

    A status on an observation, never a label on a person. "Repeated" describes
    a pattern in answers about LEFT JOIN; it does not describe the student, and
    it must always be able to reach `RESOLVED`.
    """

    OBSERVED = "observed"
    REPEATED = "repeated"
    REPAIRING = "repairing"
    RESOLVED = "resolved"
    UNCERTAIN = "uncertain"


class SignalType(str, Enum):
    """What Phase 8 asks Phase 4 to consider.

    A recommendation about *kind of work*, never a plan. Phase 8 does not build
    a mission, does not know the student's available time, and must not learn:
    that is one planning engine's job and it already exists.
    """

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


class ReasonCode(str, Enum):
    """Why a mastery estimate is what it is.

    Every one of these is produced by a deterministic check over the evidence.
    A language model may later turn a list of them into a sentence a student
    reads, but it must never be the thing that decides which ones apply -
    otherwise the explanation and the calculation can disagree and only the
    explanation is visible.
    """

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

    # Limiting - reasons a state cannot rise, which are not the same as reasons
    # to think less of the student.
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
    """One observation, normalised for the mastery arithmetic.

    Built from an `EvidenceEventProposal` without discarding what made it
    specific: `source_metadata` keeps the originating phase's own fields, so a
    flashcard's elapsed hours and a quiz question's validator version survive
    normalisation. Flattening them away would make the aggregate cheaper to
    compute and impossible to audit.

    `source_event_uuid` is the identity used for deduplication. A quiz
    submission that gets retried must not be counted twice, and the only
    reliable guard is the identifier the emitting phase already generated.
    """

    model_config = ConfigDict(frozen=True)

    uuid: UUID = Field(default_factory=uuid4)
    source_event_uuid: UUID

    student_uuid: UUID
    course_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    # Where inside the topic this lands, when the course map gives structure.
    # Without it a topic's mastery is flat and "Strong on INNER JOIN, nothing on
    # LEFT JOIN" averages into a number that describes neither.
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

    # Hours since the same material was last seen. The difference between
    # tapping a card twice in one sitting and remembering it a week later is
    # the single most informative thing about a retrieval event.
    retrieval_delay_hours: float | None = None
    same_session_repeat: bool = False

    source_quality: str = "high"
    question_quality: QualityConfidence = QualityConfidence.MEDIUM
    validity: EvidenceValidity = EvidenceValidity.VALID
    # Supplementary work is real learning and is not evidence about the course.
    # Kept identifiable rather than dropped, so a policy change can include it
    # without the history having been thrown away.
    is_supplementary: bool = False

    occurred_at: datetime
    source_metadata: dict[str, str] = Field(default_factory=dict)

    @property
    def normalized_accuracy(self) -> float | None:
        """How right the answer was, from 0 to 1.

        `None` when nothing was demonstrated. An unanswered or ungradable
        response is an absence of information, and turning it into a zero would
        manufacture evidence of failure out of somebody closing a tab.
        """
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
    """What one piece of evidence was worth, and why.

    Kept per event rather than summed away because "which evidence produced
    this estimate, and which was excluded" is the question that makes a mastery
    snapshot auditable. Without it a disputed number can only be defended by
    re-running the whole calculation and hoping.
    """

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
    """How one part of a topic stands.

    Present so that a topic is not a single flat number. A student may be
    reliable on INNER JOIN and have shown nothing at all on LEFT JOIN, and a
    model that cannot represent that will report the average and call the topic
    half-known, which is true of nothing.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    state: MasteryState = MasteryState.NOT_ENOUGH_EVIDENCE
    score: float | None = None
    confidence: Confidence = Confidence.LOW
    evidence_count: int = 0
    effective_weight: float = 0.0


class MisconceptionRecord(BaseModel):
    """One specific confusion, tracked over time.

    Describes a pattern in answers, never a property of a person, and always
    able to reach `RESOLVED`. A system that could only ever accumulate
    misconceptions would be building a permanent record of somebody's worst
    moments.
    """

    model_config = ConfigDict(frozen=True)

    code: str
    status: MisconceptionStatus = MisconceptionStatus.OBSERVED
    observation_count: int = 0
    # Correct answers on the same ground since the last observation. This is
    # what moves a misconception towards resolved.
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
    """What the estimate was built from, in terms a student could read.

    Counts of things that happened. Deliberately not the weighting arithmetic:
    a student asking "why am I Developing" is owed "four independent successes,
    one application question, no review in eighteen days", not a product of
    eight factors.
    """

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
    """The estimate for one topic, derived from evidence.

    Derived state, not history. The evidence events are the record; this is what
    they currently imply, and it must be reproducible from them. Given the same
    evidence, the same policy version and the same timestamps, rebuilding this
    has to produce exactly this - otherwise a disputed estimate can never be
    checked.
    """

    uuid: UUID = Field(default_factory=uuid4)
    student_uuid: UUID
    course_uuid: UUID | None = None
    topic_uuid: UUID
    topic_title: str = ""

    state: MasteryState = MasteryState.NOT_ENOUGH_EVIDENCE
    # Internal, 0-1. Absent while there is not enough evidence to justify a
    # number: showing 0% for a topic nobody has been asked about is a statement
    # about the student that the evidence does not support.
    internal_score: float | None = None
    confidence: Confidence = Confidence.LOW

    subskills: list[SubskillMastery] = Field(default_factory=list)
    # Parts of the topic the course map names and the evidence never touched.
    # The reason a topic with one well-evidenced corner does not become Strong.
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
    # Identifies the exact evidence set behind this snapshot, so a later rebuild
    # can tell "the model changed" from "the evidence changed".
    evidence_snapshot_hash: str = ""

    # Per-event audit. Not returned to students; kept so a disputed estimate can
    # be traced to what produced it.
    contributions: list[EvidenceContribution] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)

    # The percentage a student may be shown, or nothing. Set by the engine,
    # which clamps it into the band belonging to the state so that the number
    # and the words cannot contradict each other: "Developing, 89%" invites
    # "then why am I not Secure?", and the honest answer - that the evidence is
    # narrow rather than the answers wrong - is not what the 89% conveys.
    #
    # Withheld entirely where there is not enough evidence. An internal
    # 0.734892 shown as 73.4892% claims a precision the evidence cannot
    # support, and 0% for an unassessed topic states a fact never measured.
    display_score: int | None = None

    @property
    def unresolved_misconceptions(self) -> list[MisconceptionRecord]:
        return [m for m in self.misconceptions if m.is_unresolved]


class AdaptationSignal(BaseModel):
    """A recommendation to Phase 4, which remains free to ignore it.

    Signals describe what kind of work the evidence suggests. They never say
    when, never say for how long, and never become a mission: Phase 4 owns the
    student's time and is the only thing that knows what else is competing for
    it.
    """

    model_config = ConfigDict(frozen=True)

    signal_type: SignalType
    topic_uuid: UUID
    # For a prerequisite signal, the topic to revisit first - which is usually
    # not the topic that triggered the signal.
    target_topic_uuid: UUID | None = None
    subskills: list[str] = Field(default_factory=list)
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    # 0-1. How much this matters relative to other signals, for a planner
    # deciding between them under a fixed budget.
    urgency: float = 0.5
    misconception_codes: list[str] = Field(default_factory=list)
    note: str = ""


class MasteryChangeEvent(BaseModel):
    """A material change worth telling Phase 4 and the student about.

    Emitted only when something meaningful moved. A score drifting from 67.01 to
    67.03 is not news, and a system that announced it would train everyone to
    ignore the announcements.
    """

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
    """Why the estimate changed, in structured form.

    The reason codes are the substance and they come from deterministic checks.
    `summary` is a plain sentence assembled from them - and assembled from them,
    not written alongside them, so the words and the arithmetic cannot disagree.

    Nothing here exposes internal reasoning or infers anything about the person.
    Downward changes are stated neutrally: "recent evidence on LEFT JOIN was
    weaker" describes the evidence; "you are getting worse" describes a student,
    and is both unkind and unsupported.
    """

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
    """How a course stands overall.

    Counts of topics by state, plus what needs attention. Deliberately not a
    single percentage: averaging topic scores would let two well-known topics
    hide four that have never been assessed, and the resulting number would look
    like a grade while meaning nothing in particular.
    """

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
    # Share of the course's topics carrying enough evidence to state anything
    # about. The honest headline number, because it describes how much is known
    # rather than implying a grade.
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
