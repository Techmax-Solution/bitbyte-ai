"""Assessment contracts.

What Laravel sends to build or mark a quiz, and what comes back.

The separation this module exists to protect is between a **question** and a
**scored answer to it**. They have different lifetimes and different owners. A
question is generated once, validated, reused across students and terms, and
may later be found broken; an answer belongs to one student in one attempt and
is the thing evidence is made from. Merging them is how a question found
ambiguous in March quietly keeps the marks it gave out in January.

Three rules run through everything here.

**A question is not publishable because a model produced it.** Nothing becomes
a `Question` without a `QuestionValidation` recording which of eleven checks it
passed. `QuestionCandidate` is a distinct type precisely so that raw generation
output cannot be mistaken for something a student may be shown.

**A scored answer is evidence only if the question was valid.** Evidence
carries `validity`, and a question later found broken turns its evidence
`invalid` rather than deleting it. Phase 8 consumes valid evidence; the audit
history keeps the rest.

**Nothing here computes mastery.** Phase 7 marks answers and emits
observations. A percentage on one quiz is a fact about that quiz.

The evidence event type is the one Phase 5 defined and Phase 6 extended, not a
third. Phase 8 should have one stream to read.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.answering import SourceScope
from app.tutor.schemas import ContentProvenance, CorrectnessState, LessonCitation

# The structured citation, shared with Phases 5 and 6 rather than redefined. A
# question carries chunk and source-unit identifiers, not a printable string,
# because the whole lifecycle depends on being able to ask "is this chunk still
# indexed?" when a file is deleted.
SourceCitation = LessonCitation

# Bumped when question generation changes what it produces.
GENERATION_VERSION = "1.0.0"

# Bumped when a validator changes its verdict on the same input, so a question
# validated last term stays explainable under the rules that passed it.
VALIDATOR_VERSION = "1.0.0"

# Bumped when quiz composition changes. Stored on every quiz.
ASSESSMENT_POLICY_VERSION = "assessment_policy_v1"

# Bumped when the marking rules change. Two evaluations of one answer under the
# same evaluator version must agree.
EVALUATOR_VERSION = "1.0.0"


# --- vocabulary -------------------------------------------------------------------


class AssessmentType(str, Enum):
    """What a quiz is for.

    The type decides feedback timing, how evidence is weighted later, and how
    hard the quality gate is. MOCK_EXAM is declared and deliberately not
    implemented: Phase 9 composes whole papers with timing and balance, and a
    half-built version here would be the thing people used.
    """

    KNOWLEDGE_CHECK = "knowledge_check"
    TOPIC_QUIZ = "topic_quiz"
    CUMULATIVE_QUIZ = "cumulative_quiz"
    REVISION_QUIZ = "revision_quiz"
    MOCK_EXAM = "mock_exam"


class QuestionType(str, Enum):
    """How a question asks for its answer.

    The split that matters is not pedagogical but operational: the first five
    can be marked by comparison and the last three cannot. Calling a model to
    decide whether the student picked option B is waste, and waste at the rate
    of one request per answer.
    """

    MULTIPLE_CHOICE = "multiple_choice"
    TRUE_FALSE = "true_false"
    ORDERING = "ordering"
    MATCHING = "matching"
    NUMERIC = "numeric"

    SHORT_ANSWER = "short_answer"
    SCENARIO = "scenario"
    WORKED = "worked"
    CODE_OUTPUT = "code_output"

    @property
    def is_deterministically_scorable(self) -> bool:
        """Whether marking this needs nothing but comparison.

        CODE_OUTPUT is included: a known expected output is a string
        comparison, and reaching for a model to check one is the cost this
        property exists to avoid.
        """
        return self in {
            QuestionType.MULTIPLE_CHOICE,
            QuestionType.TRUE_FALSE,
            QuestionType.ORDERING,
            QuestionType.MATCHING,
            QuestionType.NUMERIC,
            QuestionType.CODE_OUTPUT,
        }


class Difficulty(str, Enum):
    """How much cognitive demand a question makes.

    Not length. A one-line question asking a student to predict the output of a
    join over two tables is harder than a paragraph asking them to recall a
    definition, and a generator that equated the two would produce a "hard"
    section made entirely of verbose recall.
    """

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class SkillType(str, Enum):
    """What kind of thinking a question asks for.

    Useful descriptors, not a claim to educational-science precision. They
    exist so a quiz can be composed of more than recall and so Phase 8 can tell
    "remembered the definition" from "applied it to a new case".
    """

    RECALL = "recall"
    UNDERSTANDING = "understanding"
    APPLICATION = "application"
    ANALYSIS = "analysis"
    PROCEDURAL = "procedural"
    TRANSFER = "transfer"


class QuestionValidity(str, Enum):
    """Where a question stands.

    CANDIDATE is never shown to a student. That is the whole point of having
    the state: raw generation output and a validated question are different
    things, and a single `is_published` boolean lets them be confused.
    """

    CANDIDATE = "candidate"
    VALIDATED = "validated"
    NEEDS_REVIEW = "needs_review"
    INVALID = "invalid"
    REPORTED = "reported"
    SUSPENDED = "suspended"
    SUPERSEDED = "superseded"

    @property
    def is_deliverable(self) -> bool:
        """Whether this question may be put in front of a student."""
        return self is QuestionValidity.VALIDATED


class ValidationStatus(str, Enum):
    """What the quality gate concluded."""

    VALID = "valid"
    NEEDS_REVIEW = "needs_review"
    INVALID = "invalid"


class QualityConfidence(str, Enum):
    """How much the gate trusts its own verdict.

    Travels onto the evidence, because an answer to a question the gate was
    unsure about is weaker evidence than the same answer to a clean one.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ValidationCheck(str, Enum):
    """The eleven checks a candidate faces.

    Named individually rather than folded into one verdict so the evaluation
    harness can report which gate is doing the work. A sudden shift in the mix
    says something changed upstream in extraction or retrieval, and says it
    before a student notices.
    """

    SOURCE_SUPPORT = "source_support"
    ANSWERABILITY = "answerability"
    AMBIGUITY = "ambiguity"
    COMPLETENESS = "completeness"
    EXPECTED_ANSWER = "expected_answer"
    EXPLANATION = "explanation"
    TOPIC_ALIGNMENT = "topic_alignment"
    DIFFICULTY = "difficulty"
    CITATION = "citation"
    DUPLICATE = "duplicate"
    ANSWER_LEAKAGE = "answer_leakage"


class CheckOutcome(str, Enum):
    """How one check went.

    SKIPPED is honest rather than tidy: the ambiguity check has nothing to say
    about a true/false question, and recording a pass it did not perform would
    inflate every quality figure downstream.
    """

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIPPED = "skipped"


class RejectionReason(str, Enum):
    """Why a candidate did not become a question."""

    UNSUPPORTED_ANSWER = "unsupported_answer"
    UNANSWERABLE = "unanswerable"
    AMBIGUOUS = "ambiguous"
    INCOMPLETE = "incomplete"
    WRONG_ANSWER_KEY = "wrong_answer_key"
    EXPLANATION_INCONSISTENT = "explanation_inconsistent"
    OFF_TOPIC = "off_topic"
    DIFFICULTY_MISMATCH = "difficulty_mismatch"
    INVALID_CITATION = "invalid_citation"
    DUPLICATE = "duplicate"
    ANSWER_LEAKAGE = "answer_leakage"
    MULTIPLE_CORRECT_OPTIONS = "multiple_correct_options"
    IMPLAUSIBLE_DISTRACTOR = "implausible_distractor"
    LOW_SOURCE_CONFIDENCE = "low_source_confidence"
    SOURCE_CONFLICT = "source_conflict"
    INSTRUCTION_SHAPED_CONTENT = "instruction_shaped_content"
    TRIVIAL = "trivial"


class GenerationStatus(str, Enum):
    """Whether a quiz could be built.

    Everything except GENERATED and PARTIAL is a successful response describing
    a real state of somebody's course. Generating the questions anyway from
    general knowledge is the failure every earlier phase exists to prevent.
    """

    GENERATED = "generated"
    # Some of the blueprint was met and some was not. Returned rather than
    # padded, because six good questions beat ten with four invented.
    PARTIAL = "partial"
    INSUFFICIENT_ASSESSMENT_EVIDENCE = "insufficient_assessment_evidence"
    MISSING_SOURCE_COVERAGE = "missing_source_coverage"
    BLOCKED_LOW_CONFIDENCE = "blocked_low_confidence"
    SOURCE_CONFLICT = "source_conflict"
    INVALID_TOPIC = "invalid_topic"
    NO_VALID_QUESTIONS = "no_valid_questions"


class FeedbackPolicy(str, Enum):
    """When a student may see whether they were right.

    An enum rather than a boolean because the mock case is genuinely different
    from the quiz case, and a product that only knows "immediate or not" cannot
    express it.
    """

    IMMEDIATE = "immediate"
    AFTER_SECTION = "after_section"
    AFTER_QUIZ = "after_quiz"
    NONE_UNTIL_SUBMISSION = "none_until_submission"

    @property
    def reveals_before_submission(self) -> bool:
        return self is FeedbackPolicy.IMMEDIATE


class AttemptStatus(str, Enum):
    """Where an attempt stands.

    Laravel owns this. It is declared here so the service can refuse to mark an
    answer against an attempt that is already submitted, which is the shape a
    duplicate submission takes when a retry arrives late.
    """

    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    SUBMITTED = "submitted"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    INVALIDATED = "invalidated"


class EvidenceValidity(str, Enum):
    """Whether an observation still counts.

    DISPUTED is the state a reported question's evidence enters. It is not an
    admission that the report was right - most are not - but continuing to
    treat evidence as unquestionable while its question is under review is the
    quiet failure this value exists to prevent.
    """

    VALID = "valid"
    DISPUTED = "disputed"
    INVALID = "invalid"


class ReportReason(str, Enum):
    """Why a student flagged a question."""

    INCORRECT_ANSWER = "incorrect_answer"
    AMBIGUOUS = "ambiguous"
    NOT_IN_COURSE_MATERIAL = "not_in_course_material"
    BAD_EXPLANATION = "bad_explanation"
    BROKEN_SOURCE = "broken_source"
    MISSING_CONTEXT = "missing_context"
    OTHER = "other"


class EvaluatorKind(str, Enum):
    """What marked an answer.

    Recorded on every evaluation so a disputed mark can be traced to what made
    it, and so the deterministic-versus-model ratio is a metric rather than an
    assumption.
    """

    DETERMINISTIC = "deterministic"
    RUBRIC = "rubric"
    MODEL = "model"


# --- questions --------------------------------------------------------------------


class QuestionOption(BaseModel):
    """One choice in a multiple-choice or matching question.

    `uuid` is the identity, never the position. Storing "the answer is option
    A" makes shuffling impossible and makes a question that was correct before
    a display change wrong after it.
    """

    model_config = ConfigDict(frozen=True)

    uuid: UUID = Field(default_factory=uuid4)
    text: str
    # Never sent to a client before the feedback policy permits it. The API
    # layer strips it; this model carries it because marking needs it.
    is_correct: bool = False
    # Why this distractor is wrong, shown after submission. A distractor whose
    # wrongness cannot be explained from the source is a distractor that should
    # not have been generated.
    rationale: str = ""
    source_refs: list[SourceCitation] = Field(default_factory=list)


class RubricCriterion(BaseModel):
    """One thing an answer has to contain, or must not.

    `is_critical_error` inverts the test: the criterion is satisfied by the
    answer *not* containing it. That is how a contradiction is caught - a
    student who names the right concept and then states its opposite has not
    earned partial credit for the first half.
    """

    model_config = ConfigDict(frozen=True)

    label: str
    accepted_terms: list[str] = Field(default_factory=list)
    # Negation words the criterion asserts. All must be present, because an
    # answer that drops the "no" has reversed the claim rather than paraphrased
    # it.
    required_terms: list[str] = Field(default_factory=list)
    weight: float = 1.0
    is_required: bool = True
    is_critical_error: bool = False
    source_refs: list[SourceCitation] = Field(default_factory=list)


class ScoringRubric(BaseModel):
    """How an open answer is marked.

    Structured because exact string equality marks a correct paraphrase wrong,
    and embedding similarity marks a confident wrong answer right. "LEFT JOIN
    returns all left rows" overlaps heavily with the INNER JOIN answer and is
    not it.
    """

    criteria: list[RubricCriterion] = Field(default_factory=list)
    max_score: float = 1.0
    # Whole answers that are accepted outright, for the cases where a short
    # exact answer is the point.
    acceptable_answers: list[str] = Field(default_factory=list)
    # Share of the weighted required criteria needed for full credit.
    full_credit_threshold: float = 1.0
    # Below this, the answer has not earned anything.
    partial_credit_threshold: float = 0.3
    allow_partial_credit: bool = True

    @property
    def required_criteria(self) -> list[RubricCriterion]:
        return [c for c in self.criteria if c.is_required and not c.is_critical_error]

    @property
    def critical_errors(self) -> list[RubricCriterion]:
        return [c for c in self.criteria if c.is_critical_error]


class Question(BaseModel):
    """A validated question, ready to be delivered.

    Not canonical: Laravel owns the question record and its delivery history.
    This is what the service proposes and revalidates.

    `expected_answer`, `rubric` and `options[].is_correct` are all answer
    material and none of them may reach a client before the feedback policy
    allows it. The API layer strips them; keeping them on one model is what
    lets marking happen without a second lookup.
    """

    uuid: UUID = Field(default_factory=uuid4)
    course_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    topic_title: str = ""

    assessment_type: AssessmentType = AssessmentType.TOPIC_QUIZ
    question_type: QuestionType
    prompt: str
    options: list[QuestionOption] = Field(default_factory=list)

    expected_answer: str = ""
    rubric: ScoringRubric | None = None
    explanation: str = ""

    difficulty: Difficulty = Difficulty.MEDIUM
    skill_type: SkillType = SkillType.RECALL
    max_score: float = 1.0

    provenance_type: ContentProvenance = ContentProvenance.COURSE_SOURCE
    source_refs: list[SourceCitation] = Field(default_factory=list)
    # The sentence the question was read out of, kept so a regeneration can
    # tell whether the material behind it actually changed.
    source_sentence: str = ""
    # Stable identity across regenerations, and the key the duplicate check and
    # the delivery history both use.
    fingerprint: str = ""

    validity_status: QuestionValidity = QuestionValidity.CANDIDATE
    quality_confidence: QualityConfidence = QualityConfidence.MEDIUM

    course_map_version: int = 0
    source_snapshot: str = ""
    generation_version: str = GENERATION_VERSION
    validator_version: str = VALIDATOR_VERSION
    model_version: str = ""
    prompt_version: str = ""
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def is_deliverable(self) -> bool:
        """Whether this may be put in front of a student.

        Requires both a validated status and real citations for a
        course-grounded question. Either alone is how an unvalidated or
        unsourced question reaches somebody's quiz.
        """
        if not self.validity_status.is_deliverable:
            return False
        if self.provenance_type is ContentProvenance.COURSE_SOURCE:
            return bool(self.source_refs)
        return True

    @property
    def correct_option_uuids(self) -> list[UUID]:
        return [option.uuid for option in self.options if option.is_correct]


class QuestionCandidate(BaseModel):
    """A question before the quality gate has seen it.

    A distinct type so that raw generation output cannot be mistaken for
    something deliverable anywhere in the pipeline. Nothing becomes a
    `Question` without a validation attached.
    """

    prompt: str
    question_type: QuestionType
    options: list[QuestionOption] = Field(default_factory=list)
    expected_answer: str = ""
    rubric: ScoringRubric | None = None
    explanation: str = ""

    difficulty: Difficulty = Difficulty.MEDIUM
    skill_type: SkillType = SkillType.RECALL
    max_score: float = 1.0

    provenance_type: ContentProvenance = ContentProvenance.COURSE_SOURCE
    source_refs: list[SourceCitation] = Field(default_factory=list)
    source_sentence: str = ""
    source_chunk_uuid: UUID | None = None
    fingerprint: str = ""
    topic_uuid: UUID | None = None
    topic_title: str = ""


class CheckResult(BaseModel):
    """One validator's verdict."""

    model_config = ConfigDict(frozen=True)

    check: ValidationCheck
    outcome: CheckOutcome
    detail: str = ""


class QuestionValidation(BaseModel):
    """What the quality gate decided, and on what grounds.

    Every check is recorded, including the ones that passed, because "which
    gate rejected this" and "which gates never ran" are different questions and
    a bare status answers neither.
    """

    status: ValidationStatus
    checks: list[CheckResult] = Field(default_factory=list)
    reasons: list[RejectionReason] = Field(default_factory=list)
    quality_confidence: QualityConfidence = QualityConfidence.MEDIUM
    duplicate_of_uuid: UUID | None = None
    similarity: float = 0.0
    validator_version: str = VALIDATOR_VERSION

    @property
    def is_publishable(self) -> bool:
        return self.status is not ValidationStatus.INVALID

    def outcome_for(self, check: ValidationCheck) -> CheckOutcome:
        found = next((c for c in self.checks if c.check is check), None)
        return found.outcome if found else CheckOutcome.SKIPPED


class RejectedCandidate(BaseModel):
    """A candidate that did not make it, and why.

    Returned rather than dropped. A run that produced six questions from
    nineteen candidates is telling the operator something about the material,
    and silently reporting "6" hides it.
    """

    prompt: str
    question_type: QuestionType
    difficulty: Difficulty = Difficulty.MEDIUM
    skill_type: SkillType = SkillType.RECALL
    reasons: list[RejectionReason] = Field(default_factory=list)
    failed_checks: list[ValidationCheck] = Field(default_factory=list)


# --- blueprint --------------------------------------------------------------------


class BlueprintSlot(BaseModel):
    """One requirement in a quiz's composition.

    A quiz is requested as a shape - two recall, three understanding, two
    application - rather than a count, because "eight questions" says nothing
    about whether the quiz measures anything.
    """

    model_config = ConfigDict(frozen=True)

    count: int = Field(ge=1)
    skill_type: SkillType | None = None
    difficulty: Difficulty | None = None
    question_type: QuestionType | None = None
    topic_uuid: UUID | None = None

    def matches(self, question: Question | QuestionCandidate) -> bool:
        """Whether a question could fill this slot."""
        if self.skill_type is not None and question.skill_type is not self.skill_type:
            return False
        if self.difficulty is not None and question.difficulty is not self.difficulty:
            return False
        if (
            self.question_type is not None
            and question.question_type is not self.question_type
        ):
            return False
        if self.topic_uuid is not None and question.topic_uuid != self.topic_uuid:
            return False
        return True


class QuizBlueprint(BaseModel):
    """The composition a quiz was asked for.

    Stored on the quiz so that a shortfall is explainable: "you asked for two
    hard application questions and the material supports none" is a useful
    thing to be able to say six weeks later.
    """

    assessment_type: AssessmentType = AssessmentType.TOPIC_QUIZ
    question_count: int = Field(default=8, ge=1, le=60)
    slots: list[BlueprintSlot] = Field(default_factory=list)
    allowed_question_types: list[QuestionType] = Field(default_factory=list)
    topic_uuids: list[UUID] = Field(default_factory=list)

    @property
    def required_count(self) -> int:
        return sum(slot.count for slot in self.slots) or self.question_count


class UnfulfilledRequirement(BaseModel):
    """Part of a blueprint the material could not support.

    Reported rather than quietly padded. Three bad questions are worse than
    three missing ones, and only one of those two outcomes is recoverable by
    uploading a lecture.
    """

    model_config = ConfigDict(frozen=True)

    requested: int
    delivered: int
    skill_type: SkillType | None = None
    difficulty: Difficulty | None = None
    question_type: QuestionType | None = None
    reason: str = ""

    @property
    def shortfall(self) -> int:
        """How many the material could not support."""
        return max(self.requested - self.delivered, 0)


# --- generation -------------------------------------------------------------------


class TopicRef(BaseModel):
    """One confirmed course-map topic a quiz may draw on.

    Sent rather than looked up, for the same reason the planning snapshot and
    the tutor's topic context are: the confirmed map is Laravel's, and
    questions built from the service's own idea of the topic would ignore every
    edit the student made to it.
    """

    topic_uuid: UUID
    title: str
    coverage_status: str = ""
    scope_status: str = ""
    important_concepts: list[str] = Field(default_factory=list)
    learning_objectives: list[str] = Field(default_factory=list)
    sibling_topic_titles: list[str] = Field(default_factory=list)
    # True when the student removed the topic from their confirmed map. No new
    # quiz is generated for it, and their decision is not second-guessed.
    excluded: bool = False


class QuizGenerationRequest(BaseModel):
    """Ask for a quiz.

    Confirmed topic UUIDs, never free text. A quiz built from a topic string
    cannot be tied back to the map the student confirmed, which is what every
    downstream judgement about coverage depends on.
    """

    student_uuid: UUID | None = None
    course_uuid: UUID
    course_title: str = ""
    course_map_version: int = 0

    assessment_type: AssessmentType = AssessmentType.TOPIC_QUIZ
    topics: list[TopicRef] = Field(default_factory=list)
    blueprint: QuizBlueprint | None = None

    source_scope: SourceScope = SourceScope.COURSE_MATERIALS_ONLY
    allow_supplementary: bool = False
    feedback_policy: FeedbackPolicy = FeedbackPolicy.AFTER_QUIZ

    mission_activity_uuid: UUID | None = None
    time_limit_seconds: int | None = None

    # Questions this student has seen recently, by fingerprint. Used to avoid
    # asking the same thing twice in a fortnight.
    recent_question_fingerprints: list[str] = Field(default_factory=list)
    # A validated bank Laravel already holds. Reused where it still applies,
    # which is what stops every quiz costing a full generation run.
    existing_questions: list[Question] = Field(default_factory=list)
    correlation_id: str | None = None


class Quiz(BaseModel):
    """A built quiz, before anybody has attempted it."""

    uuid: UUID = Field(default_factory=uuid4)
    course_uuid: UUID
    student_uuid: UUID | None = None
    assessment_type: AssessmentType = AssessmentType.TOPIC_QUIZ

    questions: list[Question] = Field(default_factory=list)
    blueprint: QuizBlueprint | None = None
    feedback_policy: FeedbackPolicy = FeedbackPolicy.AFTER_QUIZ
    time_limit_seconds: int | None = None

    topic_uuids: list[UUID] = Field(default_factory=list)
    mission_activity_uuid: UUID | None = None

    course_map_version: int = 0
    source_snapshot: str = ""
    assessment_policy_version: str = ASSESSMENT_POLICY_VERSION
    generation_version: str = GENERATION_VERSION
    generated_at: datetime | None = None

    @property
    def max_score(self) -> float:
        return sum(question.max_score for question in self.questions)

    @property
    def question_count(self) -> int:
        return len(self.questions)


class QuizGenerationResult(BaseModel):
    """What one generation run produced.

    A run that produced nothing is a normal outcome with a status naming which
    kind of nothing it was, not an error.
    """

    status: GenerationStatus
    quiz: Quiz | None = None
    rejected: list[RejectedCandidate] = Field(default_factory=list)
    unfulfilled: list[UnfulfilledRequirement] = Field(default_factory=list)

    requested_count: int = 0
    generated_valid_count: int = 0
    candidates_considered: int = 0
    reused_count: int = 0

    message: str = ""
    reason_code: str = ""
    retrieval_trace_id: str = ""
    warnings: list[str] = Field(default_factory=list)

    @property
    def met_blueprint(self) -> bool:
        return not self.unfulfilled


# --- attempts ---------------------------------------------------------------------


class AttemptQuestion(BaseModel):
    """One question as a particular attempt froze it.

    The display order of options is fixed here rather than computed on each
    request, which is what makes a refresh safe: question three stays question
    three, and option B stays option B.
    """

    question_uuid: UUID
    sequence: int
    option_order: list[UUID] = Field(default_factory=list)


class AttemptSnapshot(BaseModel):
    """The quiz as it was when the attempt began.

    Nothing about a live attempt is regenerated. A question revalidated
    mid-attempt, a shuffled option order, a changed feedback policy - all of
    them would mean the student answered a different quiz from the one being
    marked.
    """

    attempt_uuid: UUID = Field(default_factory=uuid4)
    quiz_uuid: UUID
    student_uuid: UUID | None = None
    course_uuid: UUID | None = None

    questions: list[AttemptQuestion] = Field(default_factory=list)
    feedback_policy: FeedbackPolicy = FeedbackPolicy.AFTER_QUIZ
    assessment_type: AssessmentType = AssessmentType.TOPIC_QUIZ
    time_limit_seconds: int | None = None

    course_map_version: int = 0
    source_snapshot: str = ""
    assessment_policy_version: str = ASSESSMENT_POLICY_VERSION
    started_at: datetime | None = None
    status: AttemptStatus = AttemptStatus.IN_PROGRESS

    # Submissions already marked, newest last. This is what makes marking
    # idempotent without the service keeping a database: a retried submission
    # naming one of these is recognised and declined. Bounded, because it is a
    # replay guard rather than an audit log - the audit log is Laravel's.
    applied_submission_uuids: list[UUID] = Field(default_factory=list)
    answered_question_uuids: list[UUID] = Field(default_factory=list)

    @property
    def remaining_question_uuids(self) -> list[UUID]:
        """What an interrupted attempt has left to answer."""
        done = set(self.answered_question_uuids)
        return [
            q.question_uuid for q in self.questions if q.question_uuid not in done
        ]

    def order_for(self, question_uuid: UUID) -> list[UUID]:
        found = next(
            (q for q in self.questions if q.question_uuid == question_uuid), None
        )
        return list(found.option_order) if found else []


class AnswerSubmission(BaseModel):
    """One answer, submitted once.

    `submission_uuid` is generated by the client and is the idempotency key. A
    dropped connection makes the same answer arrive twice, and marking it twice
    would double-count the score and emit two observations of one event.
    """

    submission_uuid: UUID = Field(default_factory=uuid4)
    attempt_uuid: UUID
    question_uuid: UUID

    # Exactly one of these carries the answer, by question type.
    selected_option_uuids: list[UUID] = Field(default_factory=list)
    text_answer: str = ""
    ordering: list[UUID] = Field(default_factory=list)
    matches: dict[str, str] = Field(default_factory=dict)
    numeric_answer: float | None = None

    submitted_at: datetime | None = None
    duration_ms: int | None = None
    hint_used: bool = False

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.selected_option_uuids,
                self.text_answer.strip(),
                self.ordering,
                self.matches,
                self.numeric_answer is not None,
            )
        )


class CriterionResult(BaseModel):
    """Whether one rubric criterion was satisfied.

    Stored rather than summed away, because "which part did I miss" is the
    question a student actually asks about a partial mark.
    """

    model_config = ConfigDict(frozen=True)

    label: str
    satisfied: bool
    is_critical_error: bool = False
    weight: float = 1.0


class MisconceptionObservation(BaseModel):
    """A specific confusion, observed once.

    An event, not a label. "Described LEFT JOIN when asked about INNER JOIN in
    this answer" is worth recording; a verdict on the student is not.
    """

    model_config = ConfigDict(frozen=True)

    misconception_code: str
    description: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source_refs: list[SourceCitation] = Field(default_factory=list)


class QuestionEvaluation(BaseModel):
    """How one answer was marked.

    `evaluation_confidence` is separate from the score on purpose. A rubric
    that matched two of three criteria cleanly is a confident partial mark; one
    that matched nothing recognisable is an uncertain zero, and the second
    should not become strong evidence.
    """

    question_uuid: UUID
    attempt_uuid: UUID | None = None
    submission_uuid: UUID | None = None

    correctness: CorrectnessState
    raw_score: float = 0.0
    max_score: float = 1.0

    criterion_results: list[CriterionResult] = Field(default_factory=list)
    misconceptions: list[MisconceptionObservation] = Field(default_factory=list)
    feedback: str = ""
    # Held back until the feedback policy allows it. Present on the model
    # because marking produces it; stripped by the API when it may not be seen.
    explanation: str = ""
    source_refs: list[SourceCitation] = Field(default_factory=list)

    evaluator: EvaluatorKind = EvaluatorKind.DETERMINISTIC
    evaluation_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence_validity: EvidenceValidity = EvidenceValidity.VALID
    hint_used: bool = False

    evaluator_version: str = EVALUATOR_VERSION
    model_version: str = ""
    prompt_version: str = ""
    evaluated_at: datetime | None = None

    @property
    def normalized_score(self) -> float:
        if self.max_score <= 0:
            return 0.0
        return round(self.raw_score / self.max_score, 4)

    @property
    def is_gradable(self) -> bool:
        return self.correctness is not CorrectnessState.UNCLEAR


class EvaluationOutcome(BaseModel):
    """The result of submitting one answer.

    Two views of the same mark, because two different things need it.

    `evaluation` is the real one. Laravel owns the record and cannot store a
    mark it was never told, so withholding it here would mean the score existed
    nowhere.

    `student_view` is what may be forwarded to the student right now. Under an
    immediate-feedback policy it is the same object; otherwise it is the mark
    with everything that reveals the answer stripped out, so that a client
    cannot read the key one question at a time. Building it here rather than
    leaving it to the caller is deliberate: "remember to strip the answer" is
    the kind of instruction that gets followed everywhere except one endpoint.

    `duplicate` is a successful outcome: the caller retried and the service
    declined to mark, score or observe the same answer twice.
    """

    evaluation: QuestionEvaluation | None = None
    student_view: QuestionEvaluation | None = None
    evidence_events: list = Field(default_factory=list)
    duplicate: bool = False
    # True when `student_view` has been stripped, so a caller forwarding the
    # wrong field is a visible mistake rather than a silent one.
    feedback_withheld: bool = False
    warnings: list[str] = Field(default_factory=list)


class TopicBreakdown(BaseModel):
    """How one topic went in a quiz.

    A description of this quiz, not of what the student knows. The distinction
    matters enough that `mastery` appears nowhere on it.
    """

    model_config = ConfigDict(frozen=True)

    topic_uuid: UUID | None = None
    topic_title: str = ""
    questions_attempted: int = 0
    questions_correct: int = 0
    raw_score: float = 0.0
    max_score: float = 0.0
    misconception_codes: list[str] = Field(default_factory=list)


class QuizResult(BaseModel):
    """How an attempt ended.

    Carries no mastery. `percentage` is the share of the marks available on
    this quiz, which is a fact about the quiz; what it implies about the
    student is Phase 8's judgement and needs more than one quiz to make.
    """

    attempt_uuid: UUID
    quiz_uuid: UUID
    student_uuid: UUID | None = None

    raw_score: float = 0.0
    max_score: float = 0.0
    question_count: int = 0
    valid_question_count: int = 0
    invalidated_question_count: int = 0
    ungraded_question_count: int = 0

    question_results: list[QuestionEvaluation] = Field(default_factory=list)
    topic_breakdown: list[TopicBreakdown] = Field(default_factory=list)
    misconceptions: list[MisconceptionObservation] = Field(default_factory=list)
    evidence_events: list = Field(default_factory=list)
    source_refs: list[SourceCitation] = Field(default_factory=list)

    # What to look at again. A recommendation to Laravel and Phase 4, never a
    # plan: Phase 7 does not rewrite anybody's mission.
    recommended_review_targets: list[str] = Field(default_factory=list)
    completed: bool = False
    warnings: list[str] = Field(default_factory=list)
    assessment_policy_version: str = ASSESSMENT_POLICY_VERSION

    @property
    def percentage(self) -> float | None:
        """Share of the marks available on this quiz.

        None when nothing valid was scored, because a percentage of zero marks
        is not zero per cent, it is an absence of information.
        """
        if self.max_score <= 0:
            return None
        return round(100 * self.raw_score / self.max_score, 1)


# --- lifecycle --------------------------------------------------------------------


class QuestionReport(BaseModel):
    """A student's complaint about a question.

    Laravel owns the report record. What the service does with it is narrower
    and more important: put the question's evidence into `disputed` until
    somebody looks, without assuming the report is right.
    """

    report_uuid: UUID = Field(default_factory=uuid4)
    question_uuid: UUID
    attempt_uuid: UUID | None = None
    student_uuid: UUID | None = None
    reason: ReportReason
    note: str = Field(default="", max_length=2000)
    reported_at: datetime | None = None


class ReportOutcome(BaseModel):
    """What a report changes."""

    question_uuid: UUID
    question_validity: QuestionValidity
    evidence_validity: EvidenceValidity
    deliverable: bool = False
    note: str = ""


class InvalidationRequest(BaseModel):
    """Confirm a question is broken.

    `affected_evidence_uuids` is supplied by Laravel because it holds the
    evidence. The service says what each one becomes; it does not go looking.
    """

    question_uuid: UUID
    reason: RejectionReason = RejectionReason.AMBIGUOUS
    note: str = ""
    affected_evidence_uuids: list[UUID] = Field(default_factory=list)
    rescore_attempts: bool = True


class InvalidationOutcome(BaseModel):
    """What invalidating a question does.

    Nothing is deleted. The question stops being delivered, its evidence turns
    invalid, and the history stays readable - which is what lets Phase 8
    recompute rather than being told a different past.
    """

    question_uuid: UUID
    question_validity: QuestionValidity = QuestionValidity.INVALID
    deliverable: bool = False
    invalidated_evidence_uuids: list[UUID] = Field(default_factory=list)
    evidence_validity: EvidenceValidity = EvidenceValidity.INVALID
    rescore_required: bool = False
    note: str = ""


class QuestionRevalidationRequest(BaseModel):
    """Re-check stored questions against the material as it stands now.

    `active_chunk_uuids` is what Laravel still has indexed. Passing it rather
    than having the service infer deletion keeps one system of record for what
    exists.
    """

    course_uuid: UUID
    topic: TopicRef
    questions: list[Question] = Field(default_factory=list)
    active_chunk_uuids: list[UUID] | None = None
    correlation_id: str | None = None


class QuestionRevalidation(BaseModel):
    """What happened to one question when its sources were re-checked."""

    question_uuid: UUID
    validity_status: QuestionValidity
    deliverable: bool
    source_refs: list[SourceCitation] = Field(default_factory=list)
    removed_source_count: int = 0
    reasons: list[RejectionReason] = Field(default_factory=list)
    note: str = ""


class RevalidationResult(BaseModel):
    """The outcome of re-checking a topic's questions."""

    topic_uuid: UUID | None = None
    topic_title: str = ""
    results: list[QuestionRevalidation] = Field(default_factory=list)
    retrieval_trace_id: str = ""
    warnings: list[str] = Field(default_factory=list)

    @property
    def invalidated_count(self) -> int:
        return sum(1 for r in self.results if not r.deliverable)
