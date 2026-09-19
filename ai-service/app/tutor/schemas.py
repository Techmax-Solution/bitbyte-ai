"""Tutor contracts.

What Laravel sends to start or advance a guided lesson, and what comes back.

Two separations run through everything here and neither may collapse.

**Plan versus content.** A `LearningSessionPlan` is the shape of the lesson:
seven steps, what each is for, roughly how long. `LessonStepContent` is the
words of one step. They are generated at different times for a reason - a
lesson written end to end in advance cannot adapt to the answer given at step
four, costs tokens for steps the student may never reach, and has to be thrown
away and rebuilt when they pause.

**Proposal versus record.** Nothing in this module is canonical. The service
proposes a plan, generates a step, judges an answer and emits evidence event
*proposals*; Laravel decides what is stored, when a session is complete and
what a student's progress is. `LearningSessionState` exists so the service can
be handed the session back on the next request rather than keeping its own
copy, which is the same division Phase 4 drew for planning and for the same
reason: two copies of a student's progress drift, and the one that drifts is
always the one nobody is watching.

Mastery appears nowhere in this file. Phase 5 observes; Phase 8 concludes.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.answering import Citation, SourceScope
from app.retrieval.search import SearchResult

# Bumped when the pedagogical rules change: step sequencing, hint escalation,
# branching or evidence strength. A session generated last month must stay
# explainable under the rules that produced it.
PEDAGOGY_VERSION = "1.0.0"

# Bumped when the trusted instruction text sent to a model changes. Stored on
# every generation so a regression can be traced to a prompt rather than to a
# model upgrade that happened the same week.
PROMPT_VERSION = "1.0.0"

# Bumped when the plan structure changes shape.
LESSON_PLAN_VERSION = "1.0.0"


# --- vocabulary -------------------------------------------------------------------


class SessionType(str, Enum):
    """What kind of learning session this is.

    The type decides the step sequence, so it is an input rather than something
    the service infers. Laravel knows why the activity was planned; guessing it
    back from the topic would be a worse answer to a question already answered.

    Quizzes, cumulative review and mock exams are deliberately absent. Those are
    assessment, they need the Phase 7 quality gates, and a lesson-embedded check
    must never be mistaken for one.
    """

    LEARN_NEW_TOPIC = "learn_new_topic"
    PREREQUISITE_REVIEW = "prerequisite_review"
    REVIEW_TOPIC = "review_topic"
    MISCONCEPTION_REPAIR = "misconception_repair"
    EXPLAIN_CONCEPT = "explain_concept"
    GUIDED_PROBLEM = "guided_problem"


class StepType(str, Enum):
    """What one step of a lesson is for.

    Each step does one job. A step that explains, demonstrates and tests at once
    is the 1,500-word monologue this phase exists to avoid.
    """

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
    """How the student is asked to participate.

    Only types the material can actually support are used. A calculation step
    over a source containing no worked numbers produces a question with no
    answer in the course.
    """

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
    """Where one step stands.

    COMPLETED is load-bearing: a completed step is never regenerated, however
    many times the page is refreshed or the provider changes underneath.
    """

    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    SKIPPED = "skipped"


class SessionState(str, Enum):
    """Where the session stands.

    A deterministic state machine owns these values (`app/tutor/state.py`). No
    model is ever asked to choose one: a language model picking the value that
    decides whether a student's progress is saved is a category error.
    """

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
    """How an answer stood up.

    Five values rather than two. Collapsing PARTIALLY_CORRECT into INCORRECT
    throws away the most useful thing a tutor can know - which part the student
    already has - and produces feedback that restarts them from nothing.
    """

    CORRECT = "correct"
    PARTIALLY_CORRECT = "partially_correct"
    INCORRECT = "incorrect"
    UNCLEAR = "unclear"
    NOT_ANSWERED = "not_answered"


class HintLevel(int, Enum):
    """How much has been given away.

    An ordered ladder, because the number is evidence. Phase 8 must be able to
    tell an independent success from a success after a worked step, and it can
    only do that if the level travels with the event.
    """

    NONE = 0
    DIRECTIONAL = 1
    STRONGER = 2
    WORKED_STEP = 3
    FULL_EXPLANATION = 4


class ContentProvenance(str, Enum):
    """Where a piece of generated content actually came from.

    AI_GENERATED_EXAMPLE is the interesting one. A practice example built from
    a rule the source teaches is legitimate and useful; citing it as though it
    appeared in the lecturer's slides is a fabrication. Both facts have to be
    representable at once.
    """

    COURSE_SOURCE = "course_source"
    AI_GENERATED_EXAMPLE = "ai_generated_example_from_supported_concept"
    SUPPLEMENTARY = "supplementary"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    # Phase 6. A card the student wrote. A legitimate study aid and not a
    # statement about what the course teaches, so it needs a label of its own
    # rather than borrowing one that implies either.
    STUDENT_CREATED = "student_created"


class EvidenceStrength(str, Enum):
    """How much one observation is worth.

    NONE exists so that passive activity can be recorded without pretending it
    means anything. Opening a lesson, reading it and pressing Continue is a
    fact about a session, not about a student.
    """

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
    # Phase 6. Spaced retrieval practice, which is a different kind of
    # observation from anything a lesson produces: the same card comes back
    # weeks later, and whether it was recalled then is the point.
    FLASHCARD_REVIEW = "flashcard_review"
    # Phase 7. A scored answer to a quality-gated question. The strongest
    # observation this product makes, and still only one observation.
    QUIZ_RESPONSE = "quiz_response"


class EvidenceSource(str, Enum):
    """Which part of the product produced an observation.

    Kept distinct from the event type so Phase 8 can weight a lesson-embedded
    check below a quality-gated Phase 7 quiz without inspecting metadata.
    """

    LESSON_STEP = "lesson_step"
    LESSON_INTERACTION = "lesson_interaction"
    LESSON_KNOWLEDGE_CHECK = "lesson_knowledge_check"
    TUTOR_EXCHANGE = "tutor_exchange"
    FLASHCARD_REVIEW = "flashcard_review"
    # Phase 7. Kept apart from the lesson-embedded check because a
    # quality-gated quiz answer is worth more than one asked mid-explanation,
    # and Phase 8 has to be able to tell them apart without reading metadata.
    TOPIC_QUIZ = "topic_quiz"
    CUMULATIVE_QUIZ = "cumulative_quiz"
    REVISION_QUIZ = "revision_quiz"


class BranchAction(str, Enum):
    """What the session does next.

    Chosen by rule, not by the model. Branching decided inside a generation call
    is branching nobody can test, explain or reproduce.
    """

    CONTINUE = "continue"
    FOCUSED_FOLLOW_UP = "focused_follow_up"
    HINT = "hint"
    SIMPLER_EXAMPLE = "simpler_example"
    MISCONCEPTION_REPAIR = "misconception_repair"
    PREREQUISITE_CHECK = "prerequisite_check"
    RE_CHECK = "re_check"
    CLOSE = "close"


class IntegrityContext(str, Enum):
    """What the student is doing with the help.

    Laravel supplies this; the service never claims to have detected cheating.
    The product's job is to be less useful as an answer machine than as a
    tutor, not to accuse anyone.
    """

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
    """Shapes a structured visual can take.

    A specification, not a picture. Rendering belongs to the frontend, which
    knows the viewport; and every one of these carries a text alternative,
    because a diagram a screen reader cannot convey is not an explanation.
    """

    FLOW = "flow"
    RELATIONSHIP = "relationship"
    TABLE = "table"
    SEQUENCE = "sequence"
    COMPARISON = "comparison"
    ANNOTATED_EXAMPLE = "annotated_example"
    CONCEPT_MAP = "concept_map"


class NextAction(str, Enum):
    """What the student should do after this session.

    A recommendation to Laravel, which owns the mission. Phase 5 never plans
    across courses and never creates a mission.
    """

    CONTINUE_MISSION = "continue_mission"
    REPEAT_TOPIC_LATER = "repeat_topic_later"
    PREREQUISITE_REVIEW = "prerequisite_review"
    ADD_MATERIAL = "add_material"
    END_SESSION = "end_session"


class TutorIntent(str, Enum):
    """What a free-form question is asking for.

    Classified deterministically from the question and the course index, never
    by asking a model to decide whether it should stay on topic.
    """

    ON_TOPIC = "on_topic"
    RELATED_COURSE_TOPIC = "related_course_topic"
    OFF_TOPIC = "off_topic"
    ASSIGNMENT_COMPLETION = "assignment_completion"
    PROVENANCE_OVERRIDE = "provenance_override"
    META = "meta"


class ReportCategory(str, Enum):
    """Why a student flagged something.

    Laravel owns the report. The service stores nothing and returns the trace
    context needed to investigate, because a report about generated content is
    useless without knowing which sources and which prompt produced it.
    """

    INCORRECT_EXPLANATION = "incorrect_explanation"
    BAD_SOURCE = "bad_source"
    BROKEN_CITATION = "broken_citation"
    UNCLEAR_QUESTION = "unclear_question"
    INAPPROPRIATE_ANSWER = "inappropriate_answer"
    OTHER = "other"


class BlockedReason(str, Enum):
    """Why a source-grounded lesson could not be built.

    Mirrors the Phase 2 resolver's reason codes rather than inventing a second
    vocabulary. Each maps to a different thing to tell the student, and
    flattening them into "not enough information" loses the distinction the
    product is built on.
    """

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
    """A pointer to the evidence behind something the tutor said.

    Built from a retrieval result rather than authored, so a citation cannot
    name a page the retriever never returned. The excerpt is carried for
    progressive disclosure: the UI shows a short label and reveals the quoted
    text when asked, rather than cluttering every paragraph.
    """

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
    """One idea an answer has to contain.

    Elements rather than a model answer, because "returns rows matching in both
    tables" and "keeps only the rows where the IDs line up" are the same answer
    and a string comparison says they are not. `label` is what the student is
    told is missing, so it is written as a phrase rather than a keyword.
    """

    model_config = ConfigDict(frozen=True)

    label: str
    accepted_terms: list[str] = Field(default_factory=list)
    # Negation words the element asserts. Every one must appear, because an
    # answer that drops the "no" from "no matching row" has not paraphrased the
    # claim, it has reversed it.
    required_terms: list[str] = Field(default_factory=list)
    is_essential: bool = True


class Distractor(BaseModel):
    """A neighbouring concept a student might answer with instead.

    Authored alongside the question from the same course material, so a
    misconception is only ever reported when the sources support saying what
    the student confused this with. Anything else would be a guess about
    somebody's mind dressed up as a diagnosis.

    `sibling_elements` carries the other concept's definition, because the
    detection is comparative: an answer is evidence of confusion when it
    matches the neighbour's definition better than the one being taught, not
    when it happens to contain a keyword.
    """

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
    """One rung of the hint ladder.

    Authored with the step, not generated on demand. A hint produced by a fresh
    model call each time costs a request per rung and can contradict the last
    one; authored rungs escalate predictably and are free.
    """

    model_config = ConfigDict(frozen=True)

    level: HintLevel
    text: str
    source_refs: list[LessonCitation] = Field(default_factory=list)


class Interaction(BaseModel):
    """What the student is asked to do, and how the answer will be judged.

    The rubric travels with the question. Evaluating an answer against a rubric
    reconstructed later is how a tutor ends up marking a student wrong for the
    answer it originally asked for.
    """

    uuid: UUID = Field(default_factory=uuid4)
    interaction_type: InteractionType
    prompt: str
    options: list[str] = Field(default_factory=list)
    # Mandatory for anything a diagram or colour carries. An interaction that
    # cannot be answered from text alone excludes part of the cohort.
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
    # Steps this one may jump to, by type. The state machine picks between
    # them; recording them on the plan keeps branching inspectable.
    branching_options: list[str] = Field(default_factory=list)
    # True for steps inserted mid-session in response to an answer. They do not
    # count against the original plan's time budget.
    is_adaptive: bool = False
    metadata: dict[str, str] = Field(default_factory=dict)


class LearningSessionPlan(BaseModel):
    """The learning sequence for one mission activity.

    One objective, not a module. `source_snapshot` and
    `generated_from_course_map_version` pin the plan to the material and the
    map it was built from, so a session that looks wrong six weeks later can be
    explained rather than re-run under different inputs and declared fine.
    """

    uuid: UUID = Field(default_factory=uuid4)
    session_uuid: UUID
    course_uuid: UUID
    topic_uuid: UUID | None = None

    session_type: SessionType
    learning_objective: str
    # True when the objective was derived rather than taken from the confirmed
    # course map. A derived objective is a reasonable reading of the topic; the
    # lecturer's stated outcome is the course's own words, and the student is
    # entitled to know which one they are being held to.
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
    """A structured description of a diagram, with its text equivalent.

    `text_alternative` is required rather than optional. A visual that only
    works as a picture excludes anyone using a screen reader and anyone on a
    connection that will not load it, and this product is built for both.
    """

    visual_type: VisualType
    title: str = ""
    # Shape depends on visual_type: nodes and edges for a flow, rows and
    # columns for a table. Kept loose because the frontend renders it and
    # freezing every variant here would make adding one a contract change.
    specification: dict = Field(default_factory=dict)
    text_alternative: str
    caption: str = ""
    source_refs: list[LessonCitation] = Field(default_factory=list)
    provenance: ContentProvenance = ContentProvenance.COURSE_SOURCE


class LessonStepContent(BaseModel):
    """The words of one step.

    Short by contract. `body` explains one concept; anything longer belongs in
    a second step where the student can interact in between.
    """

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

    # Shown verbatim to the student when sources disagree or were read badly.
    # Never merged into `body`: a caveat inside prose is a caveat nobody reads.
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
    """One specific misunderstanding, observed once.

    An event, not a label. "Confused LEFT JOIN with INNER JOIN in this answer"
    is a useful thing to record; "is a careless student" is not, and nothing in
    this product is entitled to say it.
    """

    model_config = ConfigDict(frozen=True)

    misconception_code: str
    topic_uuid: UUID | None = None
    description: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source_basis: list[LessonCitation] = Field(default_factory=list)
    detected_from_response: bool = True
    contrast: str = ""


class StudentAnswerEvaluation(BaseModel):
    """What the tutor made of an answer.

    `correct_parts` comes before `missing_parts` in every rendering of this,
    because a student who is told first what they got right reads the rest.
    """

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
    # "rubric" for the deterministic evaluator, or a model identifier. Recorded
    # so a disputed judgement can be traced to what made it.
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
    """What happens next, and why.

    `recommendations` carries advisory codes such as
    `prerequisite_check_recommended`. They are recommendations because changing
    what a student is doing is Laravel's decision and the mission's, not a
    lesson step's.
    """

    action: BranchAction
    next_state: SessionState
    next_step_uuid: UUID | None = None
    hint_level: HintLevel = HintLevel.NONE
    reason_code: str = ""
    detail: str = ""
    recommendations: list[str] = Field(default_factory=list)


# --- evidence ---------------------------------------------------------------------


class EvidenceEventProposal(BaseModel):
    """One observation about learning, offered to Phase 8.

    Deliberately carries no score and no mastery field. The whole value of
    these events is that the thing consuming them can weigh a correct answer
    after two hints differently from an independent one, and it can only do
    that if this layer reports what happened instead of what it concluded.
    """

    uuid: UUID = Field(default_factory=uuid4)

    student_uuid: UUID
    # Absent for work that belongs to no course. A review of a card the student
    # wrote themselves is a real observation about a real study session and has
    # no course behind it, the same way study planning spans every course a
    # student takes rather than naming one.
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

    # Reliability of the material the question was built from. A correct answer
    # about badly-extracted text is weaker evidence than the same answer about
    # clean text, and Phase 8 needs to know which it has.
    source_quality: str = "high"
    occurred_at: datetime | None = None
    # `provisional` marks evidence from supplementary content, which must never
    # be counted as evidence about the course. Phase 7 adds `disputed` for a
    # reported question and `invalid` for one confirmed broken.
    validity: str = "valid"
    metadata: dict[str, str] = Field(default_factory=dict)

    # --- Phase 7. Present on assessment evidence, absent elsewhere ---------------
    #
    # Added to this model rather than given one of their own: Phase 8 should
    # consume a single stream, and a parallel AssessmentEvidenceEvent would mean
    # two shapes to weigh, two validity rules and two places to forget one.
    # `session_uuid` carries the attempt identifier for assessment events.
    quiz_uuid: UUID | None = None
    question_uuid: UUID | None = None
    # A partial credit score. Kept alongside `correctness` rather than derived
    # from it, because "two of three rubric criteria" is a different fact from
    # "partially correct" and only one of them survives rounding.
    score: float | None = None
    max_score: float | None = None
    skill_type: str | None = None
    # How much the quality gate trusted the question itself. An answer to a
    # shaky question is shaky evidence however confidently it was marked.
    quality_confidence: str | None = None


# --- session state ----------------------------------------------------------------


class StepRecord(BaseModel):
    """What happened on one step.

    Enough to resume honestly: how many attempts, how much was given away,
    what was observed. Raw answer text is not kept here - it goes to Laravel
    with the evaluation and does not need a second home in the AI service.
    """

    step_uuid: UUID
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    hint_level: HintLevel = HintLevel.NONE
    last_correctness: CorrectnessState | None = None
    misconception_codes: list[str] = Field(default_factory=list)
    independent: bool = False
    completed_at: datetime | None = None


class TutorTurn(BaseModel):
    """One exchange in the session's conversation.

    Session-scoped. A previous session's turns never enter this list, because a
    question about last week's topic answered against this week's evidence is
    how a tutor starts contradicting the course.
    """

    model_config = ConfigDict(frozen=True)

    role: str
    text: str
    step_uuid: UUID | None = None
    at: datetime | None = None


class LearningSessionState(BaseModel):
    """The session as Laravel holds it, sent back on every request.

    The service keeps no copy. Everything needed to continue a lesson is in
    here, which is what makes pause, resume, a closed browser and a provider
    outage the same case: the state was never in the AI service to lose.
    """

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
    # Rolled-up text for turns dropped from `turns`, so a long session keeps
    # its thread without sending the whole transcript on every request.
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
    """The confirmed course-map topic this session teaches.

    Sent rather than looked up, for the same reason the planning snapshot is
    sent: the confirmed map is Laravel's, and a lesson generated from the AI
    service's own idea of the topic would quietly ignore every edit the student
    made.
    """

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
    # Free-text references to past papers this topic appeared in, e.g.
    # "2025 past paper, question 3". Used by "why it matters", which may report
    # that a topic has come up before and may never predict that it will again.
    past_question_refs: list[str] = Field(default_factory=list)


class MissionActivityContext(BaseModel):
    """The Phase 4 activity this session is fulfilling.

    `estimated_minutes` is a budget, not a suggestion. A twenty-minute slot
    that receives an hour of lesson is a plan the student cannot complete, and
    they blame the plan.
    """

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
    """Why a source-grounded lesson could not be built, and what to do.

    A successful response. The alternative - generating the lesson anyway from
    a model's general knowledge of the subject - is the failure every phase
    before this one was built to prevent, and it would land here, in the place
    the student is least equipped to notice.
    """

    reason: BlockedReason
    support_status: str = ""
    reason_code: str = ""
    message: str
    missing_evidence: list[str] = Field(default_factory=list)
    available_actions: list[RecoveryAction] = Field(default_factory=list)
    citations: list[LessonCitation] = Field(default_factory=list)
    conflict_citations: list[LessonCitation] = Field(default_factory=list)


class GenerationTrace(BaseModel):
    """What produced a piece of output.

    Debugging a tutor from raw logs alone means asking a student to reproduce
    something they will not reproduce. These fields travel with the output.
    """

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
    """What came of a student's answer.

    Evaluation, what happens next, the next thing to show, and the evidence the
    exchange produced - in one response, because they are one decision and
    splitting them invites the caller to apply half of it.
    """

    session_state: LearningSessionState
    evaluation: StudentAnswerEvaluation
    branch: SessionBranchDecision
    next_content: LessonStepContent | None = None
    hint: Hint | None = None
    evidence_events: list[EvidenceEventProposal] = Field(default_factory=list)
    trace: GenerationTrace
    warnings: list[str] = Field(default_factory=list)


class TutorResponse(BaseModel):
    """An answer to a free-form question inside a lesson.

    `course_uuid` and `topic_uuid` are echoed so the caller can assert they did
    not move. A question must never be able to change what course the student
    is in, and stating the context in the reply makes that checkable rather
    than assumed.
    """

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
    """How a session ended.

    Carries no score. "What improved" and "what is still uncertain" are
    observations the student can check against their own experience; a
    percentage after twenty minutes is a number they cannot.
    """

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
    """A student's complaint, with the context needed to investigate it.

    Laravel owns the report record. What the service adds is the trace: which
    sources, which prompt version, which model. Without those a report about a
    wrong explanation is a sentence nobody can act on.
    """

    session_uuid: UUID
    step_uuid: UUID | None = None
    category: ReportCategory
    note: str = ""
    citations: list[LessonCitation] = Field(default_factory=list)
    trace: GenerationTrace | None = None
    received_at: datetime | None = None
