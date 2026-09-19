"""Assessment policy.

Every threshold the quality gate and the marker depend on, in one place, under
a version.

The same argument as the planning, pedagogy and flashcard policies, and it
matters more here than in any of them. A quiz score becomes evidence, evidence
becomes a mastery estimate, and a mastery estimate changes what a student is
told to study. A threshold moved quietly propagates all the way down that chain
with nothing recording that it moved.

So `VALIDATOR_VERSION` and `EVALUATOR_VERSION` are stored on every question and
every evaluation. A question validated in March under one set of thresholds
stays explainable in June under another, and a disputed mark can be re-checked
against the rules that produced it rather than the rules in force when somebody
complained.

The blueprint defaults describe what a good quiz looks like. They are
deliberately not a demand: where the material cannot support two hard
application questions, the quiz comes back with fewer and says so, because
three bad questions are worse than three missing ones and only one of those is
fixed by uploading a lecture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from app.assessments.schemas import (
    AssessmentType,
    Difficulty,
    FeedbackPolicy,
    QuestionType,
    SkillType,
)


@dataclass(frozen=True)
class BlueprintPolicy:
    """What a quiz of each kind should look like.

    The mixes are opinions about assessment, not arithmetic. A topic quiz made
    entirely of recall measures whether somebody read the slides; one with an
    application question measures whether they can use what they read, and the
    difference is most of the point of having a quiz at all.
    """

    default_counts: dict[str, int] = field(
        default_factory=lambda: {
            AssessmentType.KNOWLEDGE_CHECK.value: 3,
            AssessmentType.TOPIC_QUIZ.value: 8,
            AssessmentType.CUMULATIVE_QUIZ.value: 12,
            AssessmentType.REVISION_QUIZ.value: 10,
        }
    )

    # Share of a quiz given to each kind of thinking, by assessment type.
    skill_mix: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            AssessmentType.KNOWLEDGE_CHECK.value: {
                SkillType.RECALL.value: 0.67,
                SkillType.UNDERSTANDING.value: 0.33,
            },
            AssessmentType.TOPIC_QUIZ.value: {
                SkillType.RECALL.value: 0.25,
                SkillType.UNDERSTANDING.value: 0.375,
                SkillType.APPLICATION.value: 0.25,
                SkillType.TRANSFER.value: 0.125,
            },
            AssessmentType.CUMULATIVE_QUIZ.value: {
                SkillType.RECALL.value: 0.2,
                SkillType.UNDERSTANDING.value: 0.3,
                SkillType.APPLICATION.value: 0.3,
                SkillType.TRANSFER.value: 0.2,
            },
            AssessmentType.REVISION_QUIZ.value: {
                SkillType.RECALL.value: 0.3,
                SkillType.UNDERSTANDING.value: 0.3,
                SkillType.APPLICATION.value: 0.4,
            },
        }
    )

    difficulty_mix: dict[str, float] = field(
        default_factory=lambda: {
            Difficulty.EASY.value: 0.25,
            Difficulty.MEDIUM.value: 0.5,
            Difficulty.HARD.value: 0.25,
        }
    )

    feedback_defaults: dict[str, str] = field(
        default_factory=lambda: {
            AssessmentType.KNOWLEDGE_CHECK.value: FeedbackPolicy.IMMEDIATE.value,
            AssessmentType.TOPIC_QUIZ.value: FeedbackPolicy.AFTER_QUIZ.value,
            AssessmentType.CUMULATIVE_QUIZ.value: FeedbackPolicy.AFTER_QUIZ.value,
            AssessmentType.REVISION_QUIZ.value: FeedbackPolicy.AFTER_QUIZ.value,
            AssessmentType.MOCK_EXAM.value: (
                FeedbackPolicy.NONE_UNTIL_SUBMISSION.value
            ),
        }
    )

    # No single topic may take more than this share of a cumulative quiz. A
    # cumulative quiz that is nine questions on one topic and one on another is
    # a topic quiz wearing the wrong label.
    maximum_topic_share: float = 0.5

    def count_for(self, assessment_type: AssessmentType) -> int:
        return self.default_counts.get(assessment_type.value, 8)

    def feedback_for(self, assessment_type: AssessmentType) -> FeedbackPolicy:
        return FeedbackPolicy(
            self.feedback_defaults.get(
                assessment_type.value, FeedbackPolicy.AFTER_QUIZ.value
            )
        )


@dataclass(frozen=True)
class QualityPolicy:
    """The thresholds the eleven validators apply.

    Every one is strict on purpose. A rejected candidate costs nothing; a
    published question that is ambiguous, wrongly keyed or unsupported costs a
    student marks they earned, and costs the product the assumption that its
    marks mean anything.
    """

    minimum_prompt_words: int = 4
    maximum_prompt_words: int = 90
    minimum_answer_words: int = 1
    maximum_answer_words: int = 60

    # Share of the expected answer's topical terms that must appear in the
    # cited source. Below this, the answer key asserts something the page does
    # not say - the worst failure available to an assessment engine, because
    # the student is marked wrong for being right.
    minimum_answer_support: float = 0.8
    # The explanation is held to the same standard as the answer.
    minimum_explanation_support: float = 0.7

    # Share of the answer's terms that may already appear in the prompt before
    # the prompt is giving the answer away.
    maximum_answer_leakage: float = 0.6

    # Two prompts this similar are the same question.
    duplicate_prompt_similarity: float = 0.8
    near_duplicate_prompt_similarity: float = 0.5
    duplicate_answer_similarity: float = 0.8

    # A distractor this close to the key is not a distractor, it is a second
    # correct answer wearing different words.
    maximum_distractor_similarity: float = 0.75
    # And one this far from everything is the "Banana" option: obviously wrong,
    # so the question tests nothing.
    minimum_distractor_relevance: float = 0.15

    minimum_options: int = 3
    maximum_options: int = 5

    # Below this reliability the source was read too badly to key an answer
    # from. Stricter than the flashcard threshold, because a flashcard the
    # student self-rates is recoverable and a marked answer is not.
    minimum_source_reliability: str = "medium"

    # How much of a topic's vocabulary a prompt must touch to count as testing
    # that topic rather than something adjacent to it.
    minimum_topic_alignment: float = 0.2


@dataclass(frozen=True)
class ScoringPolicy:
    """How answers turn into marks.

    `critical_error_forfeits_credit` is the rule worth arguing about, and it is
    set the strict way deliberately. A student who names the right concept and
    then states its opposite has not demonstrated half an understanding; they
    have demonstrated a confusion, and paying partial credit for the correct
    fragment tells them the confusion did not matter.
    """

    allow_partial_credit: bool = True
    critical_error_forfeits_credit: bool = True

    # Share of the weighted required criteria needed for each outcome.
    full_credit_threshold: float = 1.0
    partial_credit_threshold: float = 0.3

    # Ordering and matching are marked per position, so getting four of five in
    # the right place earns four fifths rather than nothing.
    ordering_partial_credit: bool = True
    matching_partial_credit: bool = True

    # Default tolerance for a numeric answer, as a fraction of the expected
    # value. A question needing a tighter one states it.
    numeric_relative_tolerance: float = 0.01

    # Below this, the marker does not know enough to mark. The answer is
    # returned as ungradable rather than guessed at, and ungradable answers do
    # not become evidence.
    minimum_evaluation_confidence: float = 0.4

    # An answer shorter than this, matching nothing, is a fragment rather than
    # a wrong claim, and asking for more is fairer than marking it.
    minimum_judgeable_terms: int = 2


@dataclass(frozen=True)
class EvidencePolicy:
    """What a scored answer is worth as an observation.

    Phase 7 emits the metadata; Phase 8 does the weighing. What is decided here
    is only which observations are fit to be weighed at all: an answer to a
    question the gate flagged, or one the marker could not grade, is recorded
    and marked so that it is not mistaken for a clean measurement.
    """

    # Assessment types whose evidence is the strong kind. A knowledge check
    # inside a lesson is a learning aid, not a measurement, and Phase 6 already
    # established that distinction for flashcards.
    scored_types: frozenset[AssessmentType] = frozenset(
        {
            AssessmentType.TOPIC_QUIZ,
            AssessmentType.CUMULATIVE_QUIZ,
            AssessmentType.REVISION_QUIZ,
            AssessmentType.MOCK_EXAM,
        }
    )

    # Hours after which answering again counts as delayed retrieval rather than
    # the same sitting. Shared with the flashcard definition on purpose.
    delayed_retrieval_hours: float = 20.0


@dataclass(frozen=True)
class GenerationPolicy:
    """How many candidates to build, and of what kinds.

    `candidates_per_question` exists because the quality gate rejects a lot,
    and it should: building three candidates to publish one is the cost of not
    publishing bad questions.
    """

    candidates_per_question: int = 3
    maximum_candidates: int = 60
    maximum_questions_per_sentence: int = 1
    maximum_questions_per_chunk: int = 4

    # A topic whose material is this thin supports recall and nothing beyond
    # it. Asking for application questions from one sentence produces questions
    # whose answers are not in the course.
    sparse_word_threshold: int = 60
    application_word_threshold: int = 120

    # Question types to try, in the order they are worth having.
    preferred_types: tuple[QuestionType, ...] = (
        QuestionType.SHORT_ANSWER,
        QuestionType.MULTIPLE_CHOICE,
        QuestionType.TRUE_FALSE,
        QuestionType.ORDERING,
        QuestionType.MATCHING,
        QuestionType.NUMERIC,
        QuestionType.SCENARIO,
    )


@dataclass(frozen=True)
class AssessmentPolicy:
    """Everything Phase 7 decides by, as one versioned value."""

    version: str = "assessment_policy_v1"
    blueprint: BlueprintPolicy = field(default_factory=BlueprintPolicy)
    quality: QualityPolicy = field(default_factory=QualityPolicy)
    scoring: ScoringPolicy = field(default_factory=ScoringPolicy)
    evidence: EvidencePolicy = field(default_factory=EvidencePolicy)
    generation: GenerationPolicy = field(default_factory=GenerationPolicy)


@lru_cache
def get_policy() -> AssessmentPolicy:
    """The policy in force.

    A function rather than a constant so a later phase can vary it per course
    or per assessment without every caller changing.
    """
    return AssessmentPolicy()


# Reliability ordering, shared with the retrieval layer's vocabulary.
RELIABILITY_RANK = {"unusable": 0, "low": 1, "medium": 2, "high": 3}


def meets_reliability(reliability: str, minimum: str) -> bool:
    """Whether a source was read well enough to key an answer from."""
    return RELIABILITY_RANK.get(reliability, 0) >= RELIABILITY_RANK.get(minimum, 0)
