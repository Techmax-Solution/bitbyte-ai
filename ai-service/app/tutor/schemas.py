"""Tutor contracts."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.answering import Citation, SourceScope
from app.retrieval.search import SearchResult

# Bumped when pedagogical rules change, so an old session stays explainable.
PEDAGOGY_VERSION = "1.0.0"

# Bumped when prompt text changes, so a regression traces to the prompt.
PROMPT_VERSION = "1.0.0"

# Bumped when the plan structure changes shape.
LESSON_PLAN_VERSION = "1.0.0"


# --- vocabulary -------------------------------------------------------------------


class SessionType(str, Enum):
    """What kind of learning session this is."""

    LEARN_NEW_TOPIC = "learn_new_topic"
    PREREQUISITE_REVIEW = "prerequisite_review"
    REVIEW_TOPIC = "review_topic"
    MISCONCEPTION_REPAIR = "misconception_repair"
    EXPLAIN_CONCEPT = "explain_concept"
    GUIDED_PROBLEM = "guided_problem"


class StepType(str, Enum):
    """What one step of a lesson is for."""

    ACTIVATE = "activate"
    GOAL = "goal"
    EXPLAIN = "explain"
    EXAMPLE = "example"
    DIAGRAM = "diagram"
    PREDICTION = "prediction"
    RECALL = "recall"
    CLASSIFICATION = "classification"
    WORKED_PROBLEM = "worked_problem"
    REFLECTION = "reflection"
    KNOWLEDGE_CHECK = "knowledge_check"
    MISCONCEPTION_REPAIR = "misconception_repair"
    SUMMARY = "summary"
    CLOSE = "close"


class InteractionType(str, Enum):
    """How the student is asked to participate."""

    MULTIPLE_CHOICE = "multiple_choice"
    TRUE_FALSE = "true_false"
    SHORT_ANSWER = "short_answer"
    PREDICTION = "prediction"
    CLASSIFICATION = "classification"
    ORDERING = "ordering"
    FILL_BLANK = "fill_blank"
    CODE_COMPLETION = "code_completion"
    CALCULATION = "calculation"
    EXPLAIN_REASONING = "explain_reasoning"
    SELECT_OUTPUT = "select_output"


class StepStatus(str, Enum):
    """Where one step stands."""

    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    SKIPPED = "skipped"


class SessionState(str, Enum):
    """Where the session stands."""

    PLANNED = "planned"
    STARTED = "started"
    ACTIVATION = "activation"
    EXPLANATION = "explanation"
    INTERACTION = "interaction"
    FEEDBACK = "feedback"
    REPAIR = "repair"
    CHECK = "check"
    SUMMARY = "summary"
    COMPLETED = "completed"

    PAUSED = "paused"
    EXITED_PARTIAL = "exited_partial"
    BLOCKED_INSUFFICIENT_EVIDENCE = "blocked_insufficient_evidence"
    FAILED = "failed"


class CorrectnessState(str, Enum):
    """How an answer stood up."""

    CORRECT = "correct"
    PARTIALLY_CORRECT = "partially_correct"
    INCORRECT = "incorrect"
    UNCLEAR = "unclear"
    NOT_ANSWERED = "not_answered"


class HintLevel(int, Enum):
    """How much has been given away."""

    NONE = 0
    DIRECTIONAL = 1
    STRONGER = 2
    WORKED_STEP = 3
    FULL_EXPLANATION = 4


class ContentProvenance(str, Enum):
    """Where a piece of generated content actually came from."""

    COURSE_SOURCE = "course_source"
    AI_GENERATED_EXAMPLE = "ai_generated_example_from_supported_concept"
    SUPPLEMENTARY = "supplementary"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    # Phase 6. A card the student wrote: a study aid, not a claim about the course.
    STUDENT_CREATED = "student_created"


class EvidenceStrength(str, Enum):
    """How much one observation is worth."""

    NONE = "none"
    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"


class LearningEvidenceType(str, Enum):
    """What kind of observation an event records."""

    STEP_VIEWED = "step_viewed"
    RECALL_RESPONSE = "recall_response"
    PREDICTION_RESPONSE = "prediction_response"
    APPLICATION_RESPONSE = "application_response"
    EXPLANATION_RESPONSE = "explanation_response"
    KNOWLEDGE_CHECK = "knowledge_check"
    MISCONCEPTION_OBSERVED = "misconception_observed"
    # Phase 6. Spaced retrieval: the same card weeks later, and whether it stuck.
    FLASHCARD_REVIEW = "flashcard_review"
    # Phase 7. The strongest observation this product makes, and still only one.
    QUIZ_RESPONSE = "quiz_response"


class EvidenceSource(str, Enum):
    """Which part of the product produced an observation."""

    LESSON_STEP = "lesson_step"
    LESSON_INTERACTION = "lesson_interaction"
    LESSON_KNOWLEDGE_CHECK = "lesson_knowledge_check"
    TUTOR_EXCHANGE = "tutor_exchange"
    FLASHCARD_REVIEW = "flashcard_review"
    # Phase 7. A gated quiz answer outweighs one asked mid-explanation.
    TOPIC_QUIZ = "topic_quiz"
    CUMULATIVE_QUIZ = "cumulative_quiz"
    REVISION_QUIZ = "revision_quiz"


class BranchAction(str, Enum):
    """What the session does next."""

    CONTINUE = "continue"
    FOCUSED_FOLLOW_UP = "focused_follow_up"
    HINT = "hint"
    SIMPLER_EXAMPLE = "simpler_example"
    MISCONCEPTION_REPAIR = "misconception_repair"
    PREREQUISITE_CHECK = "prerequisite_check"
    RE_CHECK = "re_check"
    CLOSE = "close"


class IntegrityContext(str, Enum):
    """What the student is doing with the help."""

    LEARNING = "learning"
    ASSIGNMENT_SUPPORT = "assignment_support"
    ACTIVE_ASSESSMENT_SUSPECTED = "active_assessment_suspected"


class QuickAction(str, Enum):
    """The product's tutor buttons."""

    EXPLAIN_SIMPLER = "explain_simpler"
    ANOTHER_EXAMPLE = "another_example"
    SHOW_VISUALLY = "show_visually"
    WHY_IT_MATTERS = "why_it_matters"
    TEST_ME = "test_me"
    ASK_AI = "ask_ai"


class VisualType(str, Enum):
    """Shapes a structured visual can take."""

    FLOW = "flow"
    RELATIONSHIP = "relationship"
    TABLE = "table"
    SEQUENCE = "sequence"
    COMPARISON = "comparison"
    ANNOTATED_EXAMPLE = "annotated_example"
    CONCEPT_MAP = "concept_map"


class NextAction(str, Enum):
    """What the student should do after this session."""

    CONTINUE_MISSION = "continue_mission"
    REPEAT_TOPIC_LATER = "repeat_topic_later"
    PREREQUISITE_REVIEW = "prerequisite_review"
    ADD_MATERIAL = "add_material"
    END_SESSION = "end_session"


class TutorIntent(str, Enum):
    """What a free-form question is asking for."""

    ON_TOPIC = "on_topic"
    RELATED_COURSE_TOPIC = "related_course_topic"
    OFF_TOPIC = "off_topic"
    ASSIGNMENT_COMPLETION = "assignment_completion"
    PROVENANCE_OVERRIDE = "provenance_override"
    META = "meta"


class ReportCategory(str, Enum):
    """Why a student flagged something."""

    INCORRECT_EXPLANATION = "incorrect_explanation"
    BAD_SOURCE = "bad_source"
    BROKEN_CITATION = "broken_citation"
    UNCLEAR_QUESTION = "unclear_question"
    INAPPROPRIATE_ANSWER = "inappropriate_answer"
    OTHER = "other"


class BlockedReason(str, Enum):
    """Why a source-grounded lesson could not be built."""

    NO_MATERIAL = "no_material"
    TOPIC_ABSENT = "topic_absent"
    MENTION_ONLY = "mention_only"
    IN_SCOPE_NOT_TAUGHT = "in_scope_not_taught"
    UNRELIABLE_EXTRACTION = "unreliable_extraction"
    SOURCES_DISAGREE = "sources_disagree"


class RecoveryAction(str, Enum):
    """What the student can do about missing evidence."""

    ADD_MATERIAL = "add_material"
    REVIEW_SOURCE = "review_source"
    USE_SUPPLEMENTARY = "use_supplementary"
    CHOOSE_ANOTHER_TOPIC = "choose_another_topic"


# --- citations --------------------------------------------------------------------


class LessonCitation(BaseModel):
    """A pointer to the evidence behind something the tutor said."""

    model_config = ConfigDict(frozen=True)

    material_uuid: UUID
    chunk_uuid: UUID
    source_unit_uuids: list[UUID] = Field(default_factory=list)
    locator: str
    heading: str | None = None
    provenance_type: str
    reliability: str
    excerpt: str = ""

    @classmethod
    def from_search_result(cls, result: SearchResult) -> LessonCitation:
        """Adapt a Phase 2 result without duplicating its excerpt logic."""
        return cls(**asdict(Citation.from_result(result)))

    @property
    def is_low_confidence(self) -> bool:
        return self.reliability in {"low", "unusable"}


# --- interaction ------------------------------------------------------------------


class ExpectedElement(BaseModel):
    """One idea an answer has to contain."""

    model_config = ConfigDict(frozen=True)

    label: str
    accepted_terms: list[str] = Field(default_factory=list)
    # Every one must appear: dropping "no" reverses the claim, not rephrases it.
    required_terms: list[str] = Field(default_factory=list)
    is_essential: bool = True


class Distractor(BaseModel):
    """A neighbouring concept a student might answer with instead."""

    model_config = ConfigDict(frozen=True)

    misconception_code: str
    concept_title: str = ""
    description: str
    sibling_elements: list[ExpectedElement] = Field(default_factory=list)
    match_terms: list[str] = Field(default_factory=list)
    exclude_terms: list[str] = Field(default_factory=list)
    contrast: str = ""
    source_refs: list[LessonCitation] = Field(default_factory=list)
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)


class Hint(BaseModel):
    """One rung of the hint ladder."""

    model_config = ConfigDict(frozen=True)

    level: HintLevel
    text: str
    source_refs: list[LessonCitation] = Field(default_factory=list)


class Interaction(BaseModel):
    """What the student is asked to do, and how the answer will be judged."""

    uuid: UUID = Field(default_factory=uuid4)
    interaction_type: InteractionType
    prompt: str
    options: list[str] = Field(default_factory=list)
    # Mandatory: an interaction needing a diagram excludes part of the cohort.
    text_alternative: str = ""

    expected_concept: str = ""
    expected_elements: list[ExpectedElement] = Field(default_factory=list)
    acceptable_variants: list[str] = Field(default_factory=list)
    distractors: list[Distractor] = Field(default_factory=list)
    hints: list[Hint] = Field(default_factory=list)

    is_low_stakes: bool = True
    source_refs: list[LessonCitation] = Field(default_factory=list)
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE

    @property
    def essential_elements(self) -> list[ExpectedElement]:
        return [e for e in self.expected_elements if e.is_essential]

    def hint_at(self, level: HintLevel) -> Hint | None:
        return next((h for h in self.hints if h.level == level), None)

    @property
    def max_hint_level(self) -> HintLevel:
        return max((h.level for h in self.hints), default=HintLevel.NONE)


# --- lesson plan ------------------------------------------------------------------


class LessonStep(BaseModel):
    """One planned step. Shape only - the words are generated later."""

    uuid: UUID = Field(default_factory=uuid4)
    step_type: StepType
    sequence: int = 0
    objective: str = ""
    estimated_minutes: int = Field(default=2, ge=0, le=60)

    interaction_required: bool = False
    interaction_type: InteractionType | None = None

    status: StepStatus = StepStatus.PENDING
    # Steps this one may jump to. Recorded so branching stays inspectable.
    branching_options: list[str] = Field(default_factory=list)
    # Inserted mid-session; does not count against the original time budget.
    is_adaptive: bool = False
    metadata: dict[str, str] = Field(default_factory=dict)


class LearningSessionPlan(BaseModel):
    """The learning sequence for one mission activity."""

    uuid: UUID = Field(default_factory=uuid4)
    session_uuid: UUID
    course_uuid: UUID
    topic_uuid: UUID | None = None

    session_type: SessionType
    learning_objective: str
    # Derived, not the lecturer's stated outcome. The student may need to know.
    learning_objective_is_ai_inferred: bool = False
    estimated_minutes: int = 0

    source_scope: SourceScope = SourceScope.COURSE_MATERIALS_ONLY
    coverage_status: str = ""
    support_status: str = ""

    steps: list[LessonStep] = Field(default_factory=list)

    generated_from_course_map_version: int = 0
    source_snapshot: str = ""
    retrieval_trace_id: str = ""

    pedagogy_version: str = PEDAGOGY_VERSION
    lesson_plan_version: str = LESSON_PLAN_VERSION
    prompt_version: str = PROMPT_VERSION
    model_version: str = ""
    created_at: datetime | None = None

    @property
    def planned_minutes(self) -> int:
        return sum(s.estimated_minutes for s in self.steps if not s.is_adaptive)

    @property
    def interaction_count(self) -> int:
        return sum(1 for step in self.steps if step.interaction_required)

    def step(self, step_uuid: UUID) -> LessonStep | None:
        return next((s for s in self.steps if s.uuid == step_uuid), None)

    def first_pending(self) -> LessonStep | None:
        return next((s for s in self.steps if s.status is StepStatus.PENDING), None)


# --- generated content ------------------------------------------------------------


class VisualSpec(BaseModel):
    """A structured description of a diagram, with its text equivalent."""

    visual_type: VisualType
    title: str = ""
    # Shape depends on visual_type. Loose, because the frontend renders it.
    specification: dict = Field(default_factory=dict)
    text_alternative: str
    caption: str = ""
    source_refs: list[LessonCitation] = Field(default_factory=list)
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE


class LessonStepContent(BaseModel):
    """The words of one step."""

    step_uuid: UUID
    step_type: StepType
    sequence: int = 0
    title: str = ""
    body: str = ""
    objective: str = ""

    interaction: Interaction | None = None
    visual: VisualSpec | None = None

    citations: list[LessonCitation] = Field(default_factory=list)
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    estimated_minutes: int = 0

    # Shown verbatim. Never merged into body: a caveat inside prose is unread.
    caveat: str = ""
    conflict_citations: list[LessonCitation] = Field(default_factory=list)
    supplementary_note: str | None = None
    validation_warnings: list[str] = Field(default_factory=list)

    is_supplementary: bool = False
    trace_id: str = ""

    @property
    def word_count(self) -> int:
        return len(self.body.split())


# --- evaluation -------------------------------------------------------------------


class MisconceptionObservation(BaseModel):
    """One specific misunderstanding, observed once."""

    model_config = ConfigDict(frozen=True)

    misconception_code: str
    topic_uuid: UUID | None = None
    description: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source_basis: list[LessonCitation] = Field(default_factory=list)
    detected_from_response: bool = True
    contrast: str = ""


class StudentAnswerEvaluation(BaseModel):
    """What the tutor made of an answer."""

    step_uuid: UUID
    interaction_uuid: UUID | None = None

    correctness_state: CorrectnessState
    feedback: str = ""
    correct_parts: list[str] = Field(default_factory=list)
    missing_parts: list[str] = Field(default_factory=list)
    misconceptions: list[MisconceptionObservation] = Field(default_factory=list)

    hint_recommended: bool = False
    retry_recommended: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source_refs: list[LessonCitation] = Field(default_factory=list)

    attempt: int = 1
    hint_level: HintLevel = HintLevel.NONE
    # "rubric" or a model id, so a disputed judgement traces to what made it.
    evaluator: str = "rubric"
    follow_up_prompt: str = ""

    @property
    def is_independent(self) -> bool:
        """Correct, first time, with nothing given away."""
        return (
            self.correctness_state is CorrectnessState.CORRECT
            and self.hint_level is HintLevel.NONE
            and self.attempt == 1
        )


class SessionBranchDecision(BaseModel):
    """What happens next, and why."""

    action: BranchAction
    next_state: SessionState
    next_step_uuid: UUID | None = None
    hint_level: HintLevel = HintLevel.NONE
    reason_code: str = ""
    detail: str = ""
    recommendations: list[str] = Field(default_factory=list)


# --- evidence ---------------------------------------------------------------------


class EvidenceEventProposal(BaseModel):
    """One observation about learning, offered to Phase 8."""

    uuid: UUID = Field(default_factory=uuid4)

    student_uuid: UUID
    # Absent for work belonging to no course, such as a student's own card.
    course_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    session_uuid: UUID
    step_uuid: UUID | None = None

    evidence_type: LearningEvidenceType
    evidence_source: EvidenceSource = EvidenceSource.LESSON_INTERACTION
    interaction_type: InteractionType | None = None
    correctness: CorrectnessState | None = None
    strength: EvidenceStrength = EvidenceStrength.NONE

    difficulty: str = "low_stakes"
    hint_level: HintLevel = HintLevel.NONE
    attempt_count: int = 0
    independent: bool = False
    misconception_codes: list[str] = Field(default_factory=list)

    # A correct answer about badly-extracted text is weaker evidence.
    source_quality: str = "high"
    occurred_at: datetime | None = None
    # provisional = supplementary, disputed = reported, invalid = broken.
    validity: str = "valid"
    metadata: dict[str, str] = Field(default_factory=dict)

    # --- Phase 7. Present on assessment evidence, absent elsewhere --------------
    # One stream: a parallel event model would mean two validity rules to keep.
    quiz_uuid: UUID | None = None
    question_uuid: UUID | None = None
    # Kept alongside correctness: partial credit does not survive rounding.
    score: float | None = None
    max_score: float | None = None
    skill_type: str | None = None
    # An answer to a shaky question is shaky evidence however cleanly marked.
    quality_confidence: str | None = None


# --- session state ----------------------------------------------------------------


class StepRecord(BaseModel):
    """What happened on one step."""

    step_uuid: UUID
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    hint_level: HintLevel = HintLevel.NONE
    last_correctness: CorrectnessState | None = None
    misconception_codes: list[str] = Field(default_factory=list)
    independent: bool = False
    completed_at: datetime | None = None


class TutorTurn(BaseModel):
    """One exchange in the session's conversation."""

    model_config = ConfigDict(frozen=True)

    role: str
    text: str
    step_uuid: UUID | None = None
    at: datetime | None = None


class LearningSessionState(BaseModel):
    """The session as Laravel holds it, sent back on every request."""

    session_uuid: UUID
    student_uuid: UUID
    course_uuid: UUID
    topic_uuid: UUID | None = None
    mission_activity_uuid: UUID | None = None

    session_type: SessionType = SessionType.LEARN_NEW_TOPIC
    source_scope: SourceScope = SourceScope.COURSE_MATERIALS_ONLY
    integrity_context: IntegrityContext = IntegrityContext.LEARNING

    state: SessionState = SessionState.PLANNED
    plan: LearningSessionPlan | None = None
    current_step_uuid: UUID | None = None

    step_records: list[StepRecord] = Field(default_factory=list)
    turns: list[TutorTurn] = Field(default_factory=list)
    # Rolled-up text for dropped turns, so a long session keeps its thread.
    conversation_summary: str = ""

    started_at: datetime | None = None
    updated_at: datetime | None = None

    def record(self, step_uuid: UUID) -> StepRecord | None:
        return next((r for r in self.step_records if r.step_uuid == step_uuid), None)

    def record_for(self, step_uuid: UUID) -> StepRecord:
        """The record for a step, created on first use."""
        existing = self.record(step_uuid)
        if existing is not None:
            return existing
        created = StepRecord(step_uuid=step_uuid)
        self.step_records.append(created)
        return created

    @property
    def completed_step_uuids(self) -> list[UUID]:
        return [
            r.step_uuid for r in self.step_records if r.status is StepStatus.COMPLETED
        ]

    @property
    def hints_used(self) -> int:
        return sum(int(r.hint_level) for r in self.step_records)

    @property
    def is_resumable(self) -> bool:
        return self.state in {
            SessionState.PAUSED,
            SessionState.EXITED_PARTIAL,
            SessionState.FAILED,
        }


# --- inputs from Laravel ----------------------------------------------------------


class ConfirmedTopicContext(BaseModel):
    """The confirmed course-map topic this session teaches."""

    topic_uuid: UUID | None = None
    title: str
    course_map_version: int = 0
    sequence: int = 0

    scope_status: str = ""
    coverage_status: str = ""
    learning_objectives: list[str] = Field(default_factory=list)
    important_concepts: list[str] = Field(default_factory=list)

    prerequisite_topic_titles: list[str] = Field(default_factory=list)
    blocks_topic_titles: list[str] = Field(default_factory=list)
    # May report that a topic has come up before, never predict that it will.
    past_question_refs: list[str] = Field(default_factory=list)


class MissionActivityContext(BaseModel):
    """The Phase 4 activity this session is fulfilling."""

    mission_uuid: UUID | None = None
    mission_activity_uuid: UUID | None = None
    activity_type: str = "learn_new_topic"
    estimated_minutes: int = Field(default=20, ge=1, le=180)
    reason_codes: list[str] = Field(default_factory=list)


class SessionStartRequest(BaseModel):
    """Everything needed to open a lesson."""

    session_uuid: UUID = Field(default_factory=uuid4)
    student_uuid: UUID
    course_uuid: UUID
    course_title: str = ""

    topic: ConfirmedTopicContext
    activity: MissionActivityContext = Field(default_factory=MissionActivityContext)
    session_type: SessionType = SessionType.LEARN_NEW_TOPIC

    source_scope: SourceScope = SourceScope.COURSE_MATERIALS_ONLY
    allow_supplementary: bool = False
    integrity_context: IntegrityContext = IntegrityContext.LEARNING

    correlation_id: str | None = None


# --- outputs ----------------------------------------------------------------------


class InsufficientEvidenceOutcome(BaseModel):
    """Why a source-grounded lesson could not be built, and what to do."""

    reason: BlockedReason
    support_status: str = ""
    reason_code: str = ""
    message: str
    missing_evidence: list[str] = Field(default_factory=list)
    available_actions: list[RecoveryAction] = Field(default_factory=list)
    citations: list[LessonCitation] = Field(default_factory=list)
    conflict_citations: list[LessonCitation] = Field(default_factory=list)


class GenerationTrace(BaseModel):
    """What produced a piece of output."""

    session_uuid: UUID
    course_uuid: UUID
    topic_uuid: UUID | None = None
    mission_activity_uuid: UUID | None = None

    course_map_version: int = 0
    source_snapshot: str = ""
    retrieval_trace_id: str = ""

    model: str = ""
    model_version: str = ""
    prompt_version: str = PROMPT_VERSION
    pedagogy_version: str = PEDAGOGY_VERSION
    lesson_plan_version: str = LESSON_PLAN_VERSION


class SessionStartResult(BaseModel):
    """A started session, or an honest account of why it could not start."""

    session_state: LearningSessionState
    plan: LearningSessionPlan | None = None
    first_step: LessonStepContent | None = None
    blocked: InsufficientEvidenceOutcome | None = None
    trace: GenerationTrace
    warnings: list[str] = Field(default_factory=list)

    @property
    def is_blocked(self) -> bool:
        return self.blocked is not None


class StepResult(BaseModel):
    """One generated step, with the session state that goes with it."""

    session_state: LearningSessionState
    content: LessonStepContent | None = None
    blocked: InsufficientEvidenceOutcome | None = None
    evidence_events: list[EvidenceEventProposal] = Field(default_factory=list)
    trace: GenerationTrace
    warnings: list[str] = Field(default_factory=list)


class ResponseResult(BaseModel):
    """What came of a student's answer."""

    session_state: LearningSessionState
    evaluation: StudentAnswerEvaluation
    branch: SessionBranchDecision
    next_content: LessonStepContent | None = None
    hint: Hint | None = None
    evidence_events: list[EvidenceEventProposal] = Field(default_factory=list)
    trace: GenerationTrace
    warnings: list[str] = Field(default_factory=list)


class TutorResponse(BaseModel):
    """An answer to a free-form question inside a lesson."""

    session_uuid: UUID
    course_uuid: UUID
    topic_uuid: UUID | None = None
    step_uuid: UUID | None = None

    intent: TutorIntent
    answer: str
    citations: list[LessonCitation] = Field(default_factory=list)
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    is_supplementary: bool = False
    supplementary_note: str | None = None
    connects_back: str = ""
    missing_evidence: list[str] = Field(default_factory=list)
    conflict_citations: list[LessonCitation] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)

    suggested_actions: list[RecoveryAction] = Field(default_factory=list)
    evidence_events: list[EvidenceEventProposal] = Field(default_factory=list)
    trace: GenerationTrace | None = None


class QuickActionResult(BaseModel):
    """What a tutor button produced."""

    action: QuickAction
    session_uuid: UUID
    step_uuid: UUID | None = None

    body: str = ""
    visual: VisualSpec | None = None
    interaction: Interaction | None = None
    citations: list[LessonCitation] = Field(default_factory=list)
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    is_supplementary: bool = False
    supplementary_note: str | None = None
    blocked: InsufficientEvidenceOutcome | None = None
    validation_warnings: list[str] = Field(default_factory=list)
    trace: GenerationTrace | None = None


class SessionCompletion(BaseModel):
    """How a session ended."""

    session_uuid: UUID
    objective: str = ""
    completed: bool = False
    partial: bool = False
    resume_step_uuid: UUID | None = None

    what_improved: list[str] = Field(default_factory=list)
    remaining_uncertainty: list[str] = Field(default_factory=list)
    source_refs: list[LessonCitation] = Field(default_factory=list)
    evidence_events: list[EvidenceEventProposal] = Field(default_factory=list)

    recommended_next_action: NextAction = NextAction.CONTINUE_MISSION
    recommendations: list[str] = Field(default_factory=list)

    steps_total: int = 0
    steps_completed: int = 0
    interactions_attempted: int = 0
    interactions_correct: int = 0
    independent_successes: int = 0
    hints_used: int = 0

    summary: str = ""
    warnings: list[str] = Field(default_factory=list)
    pedagogy_version: str = PEDAGOGY_VERSION


class IssueReport(BaseModel):
    """A student's complaint, with the context needed to investigate it."""

    session_uuid: UUID
    step_uuid: UUID | None = None
    category: ReportCategory
    note: str = ""
    citations: list[LessonCitation] = Field(default_factory=list)
    trace: GenerationTrace | None = None
    received_at: datetime | None = None
