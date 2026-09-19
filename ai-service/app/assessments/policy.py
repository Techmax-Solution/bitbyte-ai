"""Assessment policy."""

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
    """What a quiz of each kind should look like."""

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

    # Nine questions on one topic is a topic quiz wearing the wrong label.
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
    """The thresholds the eleven validators apply."""

    minimum_prompt_words: int = 4
    maximum_prompt_words: int = 90
    minimum_answer_words: int = 1
    maximum_answer_words: int = 60

    # Below this the key asserts what the page does not say: the worst failure here.
    minimum_answer_support: float = 0.8
    # The explanation is held to the same standard as the answer.
    minimum_explanation_support: float = 0.7

    # Above this, the prompt is giving the answer away.
    maximum_answer_leakage: float = 0.6

    # Two prompts this similar are the same question.
    duplicate_prompt_similarity: float = 0.8
    near_duplicate_prompt_similarity: float = 0.5
    duplicate_answer_similarity: float = 0.8

    # This close to the key is a second correct answer wearing different words.
    maximum_distractor_similarity: float = 0.75
    # This far from everything is the "Banana" option: the question tests nothing.
    minimum_distractor_relevance: float = 0.15

    minimum_options: int = 3
    maximum_options: int = 5

    # Stricter than the flashcard threshold: a marked answer is not recoverable.
    minimum_source_reliability: str = "medium"

    # Enough to be testing the topic rather than something adjacent to it.
    minimum_topic_alignment: float = 0.2


@dataclass(frozen=True)
class ScoringPolicy:
    """How answers turn into marks."""

    allow_partial_credit: bool = True
    critical_error_forfeits_credit: bool = True

    # Share of the weighted required criteria needed for each outcome.
    full_credit_threshold: float = 1.0
    partial_credit_threshold: float = 0.3

    # Four of five in the right place earns four fifths, not nothing.
    ordering_partial_credit: bool = True
    matching_partial_credit: bool = True

    # A fraction of the expected value. A question needing tighter states it.
    numeric_relative_tolerance: float = 0.01

    # Returned as ungradable rather than guessed at, and never becomes evidence.
    minimum_evaluation_confidence: float = 0.4

    # A fragment rather than a wrong claim; asking for more is fairer.
    minimum_judgeable_terms: int = 2


@dataclass(frozen=True)
class EvidencePolicy:
    """What a scored answer is worth as an observation."""

    # A knowledge check inside a lesson is a learning aid, not a measurement.
    scored_types: frozenset[AssessmentType] = frozenset(
        {
            AssessmentType.TOPIC_QUIZ,
            AssessmentType.CUMULATIVE_QUIZ,
            AssessmentType.REVISION_QUIZ,
            AssessmentType.MOCK_EXAM,
        }
    )

    # Shared with the flashcard definition on purpose.
    delayed_retrieval_hours: float = 20.0


@dataclass(frozen=True)
class GenerationPolicy:
    """How many candidates to build, and of what kinds."""

    candidates_per_question: int = 3
    maximum_candidates: int = 60
    maximum_questions_per_sentence: int = 1
    maximum_questions_per_chunk: int = 4

    # Application questions from one sentence have answers not in the course.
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
    """The policy in force."""
    return AssessmentPolicy()


# Reliability ordering, shared with the retrieval layer's vocabulary.
RELIABILITY_RANK = {"unusable": 0, "low": 1, "medium": 2, "high": 3}


def meets_reliability(reliability: str, minimum: str) -> bool:
    """Whether a source was read well enough to key an answer from."""
    return RELIABILITY_RANK.get(reliability, 0) >= RELIABILITY_RANK.get(minimum, 0)
