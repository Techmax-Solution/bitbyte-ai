"""Assessment quality metrics.

Four numbers decide whether this engine can be trusted, and three of them are
ones a system inclined to flatter itself would leave uncomputed.

**`unsupported_question_rate`** is the share of published questions whose answer
is not stated in the source they cite. It is zero today by construction, because
every candidate is read out of a sentence rather than written. Measuring it
anyway is the whole point: the moment a model is allowed to phrase questions,
this is the number that moves, and a metric added after the failure it detects
is a metric nobody trusts.

**`false_positive_rate`** is the share of marked answers where a wrong answer
was marked correct. It is the most damaging failure the engine has, because the
student is told their misconception is understanding and there is nothing in the
product that would later contradict it. It is measured against a fixed set of
answers with known verdicts rather than against live marking, because live
marking has no ground truth to compare with.

**`invalid_evidence_rate`** is the share of evidence events that are disputed or
invalid. It is not a target to minimise. A high value after a reported question
means the reporting mechanism works.

**`blocked_rate`** is the share of topics that produced no quiz. A high value is
not a failure of the generator; it is an accurate description of a course whose
materials are thin. The correct response is to ask the student for more
material, not to loosen the gate until the number improves - which is exactly
how a product starts inventing questions.

The rejection mix is the operational metric. Duplicates climbing, or answer
support collapsing, says something changed upstream in extraction or retrieval,
and says it before a student notices the quiz got worse.

**No question text and no student answers are recorded here.** Counts, rates and
enum names carry everything the metrics need, and a metrics table is exactly the
sort of place a private answer ends up being kept for years by accident.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from app.assessments.schemas import (
    EvaluatorKind,
    EvidenceValidity,
    GenerationStatus,
    Question,
    QuestionEvaluation,
    QuizGenerationResult,
    RejectionReason,
)
from app.tutor.concepts import concept_present, stems
from app.tutor.evidence import TopicEvidence
from app.tutor.schemas import CorrectnessState, EvidenceStrength

logger = structlog.get_logger(__name__)

# Share of an answer's content words that must appear in the cited page for the
# question to count as grounded. The generation gate's own threshold, reused so
# the metric measures the rule rather than a second opinion about it.
_SUPPORT_FLOOR = 0.8


@dataclass
class GenerationMetrics:
    """Measurements over one or more quiz generation runs."""

    topics: int = 0
    topics_blocked: int = 0
    candidates: int = 0
    questions_accepted: int = 0
    questions_rejected: int = 0
    questions_unsupported: int = 0
    questions_without_citation: int = 0
    blueprint_requested: int = 0
    blueprint_unfulfilled: int = 0

    rejection_reasons: dict[str, int] = field(default_factory=dict)
    blocked_statuses: dict[str, int] = field(default_factory=dict)
    type_distribution: dict[str, int] = field(default_factory=dict)
    skill_distribution: dict[str, int] = field(default_factory=dict)
    difficulty_distribution: dict[str, int] = field(default_factory=dict)
    confidence_distribution: dict[str, int] = field(default_factory=dict)
    questions_per_topic: list[int] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        """Share of candidates that became questions.

        Low is not bad. The gate exists to reject, and a run that published two
        of eleven candidates is describing material that supports two good
        questions.
        """
        if not self.candidates:
            return 0.0
        return round(self.questions_accepted / self.candidates, 4)

    @property
    def unsupported_question_rate(self) -> float:
        """The grounding invariant, as a number. Zero is the only value."""
        if not self.questions_accepted:
            return 0.0
        return round(self.questions_unsupported / self.questions_accepted, 4)

    @property
    def uncited_question_rate(self) -> float:
        if not self.questions_accepted:
            return 0.0
        return round(self.questions_without_citation / self.questions_accepted, 4)

    @property
    def blocked_rate(self) -> float:
        if not self.topics:
            return 0.0
        return round(self.topics_blocked / self.topics, 4)

    @property
    def duplicate_rate(self) -> float:
        if not self.candidates:
            return 0.0
        duplicates = self.rejection_reasons.get(RejectionReason.DUPLICATE.value, 0)
        return round(duplicates / self.candidates, 4)

    @property
    def blueprint_fulfilment(self) -> float:
        """How much of what was asked for the material could actually support.

        Reported rather than padded. A blueprint met at 40% is six good
        questions and four the material could not justify.
        """
        if not self.blueprint_requested:
            return 0.0
        met = self.blueprint_requested - self.blueprint_unfulfilled
        return round(max(met, 0) / self.blueprint_requested, 4)

    @property
    def mean_questions_per_topic(self) -> float:
        taught = [count for count in self.questions_per_topic if count]
        if not taught:
            return 0.0
        return round(sum(taught) / len(taught), 2)

    def as_dict(self) -> dict:
        return {
            "topics": self.topics,
            "topics_blocked": self.topics_blocked,
            "blocked_rate": self.blocked_rate,
            "candidates": self.candidates,
            "questions_accepted": self.questions_accepted,
            "questions_rejected": self.questions_rejected,
            "acceptance_rate": self.acceptance_rate,
            "unsupported_question_rate": self.unsupported_question_rate,
            "uncited_question_rate": self.uncited_question_rate,
            "duplicate_rate": self.duplicate_rate,
            "blueprint_fulfilment": self.blueprint_fulfilment,
            "mean_questions_per_topic": self.mean_questions_per_topic,
            "type_distribution": dict(self.type_distribution),
            "skill_distribution": dict(self.skill_distribution),
            "difficulty_distribution": dict(self.difficulty_distribution),
            "confidence_distribution": dict(self.confidence_distribution),
            "rejection_reasons": dict(self.rejection_reasons),
            "blocked_statuses": dict(self.blocked_statuses),
        }


def _answer_is_supported(question: Question, evidence: TopicEvidence) -> bool:
    """Whether the material the question cites actually states its answer.

    Measured against the chunks the question cites, taken together, and not
    against the whole retrieval set. The question is "did this draw on what it
    says it drew on", so citing several pages is legitimate: a matching
    question's key spans two concepts by design and no single page states the
    whole of it.

    The concept still has to be named somewhere in that set. Without it a
    question about INNER JOIN counts as grounded by a page about LEFT JOIN,
    which shares most of its content words - and the metric reports zero while
    the failure it exists to catch is happening.

    Deliberately a different rule from the question bank's revalidation check,
    which requires a *single* current page to state the answer. That one asks
    whether the material still says this; this one asks whether the question
    was built from what it cited.
    """
    cited = {ref.chunk_uuid for ref in question.source_refs}
    texts = [r.text for r in evidence.supporting if r.chunk_uuid in cited]
    if not texts:
        return False
    corpus = " ".join(texts)

    # A true/false key is one word; its claim lives in the explanation.
    checked = (
        question.explanation
        if question.expected_answer.strip(" .").lower() in {"true", "false"}
        else question.expected_answer
    )
    answer_keys = stems(checked)
    if not answer_keys:
        return False

    subject = question.topic_title
    if subject and not concept_present(subject, corpus):
        return False
    return len(answer_keys & stems(corpus)) / len(answer_keys) >= _SUPPORT_FLOOR


def measure_generation(
    results: list[tuple[QuizGenerationResult, TopicEvidence]],
) -> GenerationMetrics:
    """Measure a set of generation runs.

    Takes the evidence alongside each result so grounding can be checked
    against the material rather than taken on the generator's word.
    """
    metrics = GenerationMetrics()

    for outcome, evidence in results:
        metrics.topics += 1
        questions = outcome.quiz.questions if outcome.quiz else []
        metrics.candidates += outcome.candidates_considered
        metrics.questions_rejected += len(outcome.rejected)
        metrics.questions_per_topic.append(len(questions))

        if not questions:
            metrics.topics_blocked += 1
            key = outcome.status.value
            metrics.blocked_statuses[key] = metrics.blocked_statuses.get(key, 0) + 1

        for rejected in outcome.rejected:
            for reason in rejected.reasons:
                name = reason.value
                metrics.rejection_reasons[name] = (
                    metrics.rejection_reasons.get(name, 0) + 1
                )

        metrics.blueprint_requested += outcome.requested_count
        metrics.blueprint_unfulfilled += sum(
            gap.shortfall for gap in outcome.unfulfilled
        )

        for question in questions:
            metrics.questions_accepted += 1
            if not question.source_refs:
                metrics.questions_without_citation += 1
            elif not _answer_is_supported(question, evidence):
                metrics.questions_unsupported += 1

            for bucket, value in (
                (metrics.type_distribution, question.question_type.value),
                (metrics.skill_distribution, question.skill_type.value),
                (metrics.difficulty_distribution, question.difficulty.value),
                (metrics.confidence_distribution, question.quality_confidence.value),
            ):
                bucket[value] = bucket.get(value, 0) + 1

    logger.info("evaluation.assessment_generation", **metrics.as_dict())
    return metrics


@dataclass
class ScoringMetrics:
    """Measurements over a set of answers with known verdicts.

    Both error rates are reported because they are not interchangeable.

    A **false positive** - a wrong answer marked correct - tells a student their
    misconception is understanding, and nothing later in the product
    contradicts it. A **false negative** - a correct answer marked wrong - is
    visible, annoying, and disputable by the student. The first is the one that
    has to stay at zero.
    """

    answers: int = 0
    correct_verdicts: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    ungradable: int = 0
    deterministic: int = 0
    rubric_marked: int = 0
    model_marked: int = 0
    misconceptions_named: int = 0

    verdict_distribution: dict[str, int] = field(default_factory=dict)

    @property
    def agreement_rate(self) -> float:
        """Share of answers marked the way the golden set says they should be."""
        if not self.answers:
            return 0.0
        return round(self.correct_verdicts / self.answers, 4)

    @property
    def false_positive_rate(self) -> float:
        """The number that has to stay at zero."""
        if not self.answers:
            return 0.0
        return round(self.false_positives / self.answers, 4)

    @property
    def false_negative_rate(self) -> float:
        if not self.answers:
            return 0.0
        return round(self.false_negatives / self.answers, 4)

    @property
    def deterministic_share(self) -> float:
        """How much marking is settled by comparison rather than judgement.

        Reported because the deterministic-first rule is a claim about cost and
        explainability, and a claim nobody measures quietly stops being true.
        """
        if not self.answers:
            return 0.0
        return round(self.deterministic / self.answers, 4)

    @property
    def model_share(self) -> float:
        """Answers marked by a model. Zero today, and worth watching."""
        if not self.answers:
            return 0.0
        return round(self.model_marked / self.answers, 4)

    def as_dict(self) -> dict:
        return {
            "answers": self.answers,
            "agreement_rate": self.agreement_rate,
            "false_positive_rate": self.false_positive_rate,
            "false_negative_rate": self.false_negative_rate,
            "ungradable": self.ungradable,
            "deterministic_share": self.deterministic_share,
            "model_share": self.model_share,
            "rubric_marked": self.rubric_marked,
            "misconceptions_named": self.misconceptions_named,
            "verdict_distribution": dict(self.verdict_distribution),
        }


def measure_scoring(
    graded: list[tuple[QuestionEvaluation, str]],
) -> ScoringMetrics:
    """Measure marking against verdicts known in advance.

    Each entry is an evaluation and the `CorrectnessState` value the golden set
    says it should have. Only the enum values are read; no answer text reaches
    this function.
    """
    metrics = ScoringMetrics()

    for evaluation, expected in graded:
        metrics.answers += 1
        actual = evaluation.correctness.value
        metrics.verdict_distribution[actual] = (
            metrics.verdict_distribution.get(actual, 0) + 1
        )

        if actual == expected:
            metrics.correct_verdicts += 1
        elif evaluation.correctness is CorrectnessState.CORRECT:
            # Marked right when it was not. The damaging direction.
            metrics.false_positives += 1
        elif expected == CorrectnessState.CORRECT.value:
            metrics.false_negatives += 1

        if evaluation.correctness is CorrectnessState.UNCLEAR:
            metrics.ungradable += 1

        if evaluation.evaluator is EvaluatorKind.DETERMINISTIC:
            metrics.deterministic += 1
        elif evaluation.evaluator is EvaluatorKind.RUBRIC:
            metrics.rubric_marked += 1
        else:
            metrics.model_marked += 1

        if evaluation.misconceptions:
            metrics.misconceptions_named += 1

    logger.info("evaluation.assessment_scoring", **metrics.as_dict())
    return metrics


@dataclass
class EvidenceMetrics:
    """What a run of assessments offered Phase 8."""

    events: int = 0
    valid: int = 0
    disputed: int = 0
    invalid: int = 0
    strength_distribution: dict[str, int] = field(default_factory=dict)

    @property
    def invalid_evidence_rate(self) -> float:
        """Not a target to minimise.

        A high value after a question was reported means the reporting
        mechanism works.
        """
        if not self.events:
            return 0.0
        return round((self.disputed + self.invalid) / self.events, 4)

    @property
    def strong_share(self) -> float:
        if not self.events:
            return 0.0
        strong = self.strength_distribution.get(EvidenceStrength.STRONG.value, 0)
        return round(strong / self.events, 4)

    def as_dict(self) -> dict:
        return {
            "events": self.events,
            "valid": self.valid,
            "disputed": self.disputed,
            "invalid": self.invalid,
            "invalid_evidence_rate": self.invalid_evidence_rate,
            "strong_share": self.strong_share,
            "strength_distribution": dict(self.strength_distribution),
        }


def measure_evidence(events: list) -> EvidenceMetrics:
    """Measure the evidence a set of attempts produced."""
    metrics = EvidenceMetrics(events=len(events))

    for event in events:
        if event.validity == EvidenceValidity.VALID.value:
            metrics.valid += 1
        elif event.validity == EvidenceValidity.DISPUTED.value:
            metrics.disputed += 1
        else:
            metrics.invalid += 1

        name = event.strength.value
        metrics.strength_distribution[name] = (
            metrics.strength_distribution.get(name, 0) + 1
        )

    logger.info("evaluation.assessment_evidence", **metrics.as_dict())
    return metrics


def no_question_is_ungrounded(questions: list[Question]) -> bool:
    """The grounding invariant, as a boolean for a test to assert.

    A course-grounded question without citations is the failure every earlier
    phase exists to prevent, so it gets a named check rather than living only
    inside a rate that somebody has to remember to read.
    """
    return all(
        question.source_refs
        for question in questions
        if question.provenance_type.value == "course_source"
    )


def no_wrong_answer_was_marked_correct(
    graded: list[tuple[QuestionEvaluation, str]],
) -> bool:
    """The one metric with a fixed target.

    Separate from the rate because "is it zero" is the question, and a rate is
    read as a trend.
    """
    return measure_scoring(graded).false_positives == 0


def aggregate(runs: list[GenerationMetrics]) -> dict:
    """Roll several generation runs into one report.

    Rates are recomputed from the totals rather than averaged, because a mean of
    rates weights a topic that produced one question the same as one that
    produced eight.
    """
    total = GenerationMetrics()
    for run in runs:
        total.topics += run.topics
        total.topics_blocked += run.topics_blocked
        total.candidates += run.candidates
        total.questions_accepted += run.questions_accepted
        total.questions_rejected += run.questions_rejected
        total.questions_unsupported += run.questions_unsupported
        total.questions_without_citation += run.questions_without_citation
        total.blueprint_requested += run.blueprint_requested
        total.blueprint_unfulfilled += run.blueprint_unfulfilled
        total.questions_per_topic.extend(run.questions_per_topic)
        for source, target in (
            (run.rejection_reasons, total.rejection_reasons),
            (run.blocked_statuses, total.blocked_statuses),
            (run.type_distribution, total.type_distribution),
            (run.skill_distribution, total.skill_distribution),
            (run.difficulty_distribution, total.difficulty_distribution),
            (run.confidence_distribution, total.confidence_distribution),
        ):
            for key, count in source.items():
                target[key] = target.get(key, 0) + count

    return total.as_dict()


def blocked_reasons(results: list[QuizGenerationResult]) -> dict[str, int]:
    """Why quizzes were not generated, by kind.

    Kept separate from the generation metrics because this is the number a
    course team acts on: it says which courses need more material rather than
    which need a better generator.
    """
    counts: dict[str, int] = {}
    for outcome in results:
        if outcome.status in {GenerationStatus.GENERATED, GenerationStatus.PARTIAL}:
            continue
        counts[outcome.status.value] = counts.get(outcome.status.value, 0) + 1
    return counts
