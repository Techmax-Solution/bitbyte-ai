"""Marking answers.

Deterministic first, and for most question types deterministic only.

The rule this module exists to enforce: **do not call a model to decide whether
the student picked option B.** Multiple choice, true/false, ordering, matching,
numeric answers and known code output are all settled by comparison. Reaching
for a language model to check one costs a request per answer, introduces
variance into a mark that should never vary, and makes a disputed score
impossible to explain.

Short answers are the case that genuinely needs judgement, and they get a
rubric rather than a model: criteria read out of the lecturer's own sentence,
marked by concept coverage. Two things that look like reasonable approaches and
are not:

- **Exact string comparison** marks a correct paraphrase wrong. A student who
  writes "the rows that line up in both tables" has answered the question.
- **Embedding similarity** marks a confident wrong answer right. "LEFT JOIN
  returns all rows from the left table" overlaps heavily with the INNER JOIN
  answer and is not it. This is the failure worth guarding hardest, because it
  is the one that silently rewards the exact misconception the course is trying
  to correct.

Partial credit is real and is bounded by one rule: a critical error forfeits
it. A student who names the right concept and then states its opposite has
demonstrated a confusion, not half an understanding, and paying for the correct
fragment tells them the contradiction did not matter.

Nothing here computes mastery. A score is a fact about one question.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from uuid import UUID

import structlog

from app.assessments.policy import AssessmentPolicy, get_policy
from app.assessments.schemas import (
    EVALUATOR_VERSION,
    AnswerSubmission,
    CriterionResult,
    EvaluatorKind,
    EvidenceValidity,
    MisconceptionObservation,
    Question,
    QuestionEvaluation,
    QuestionType,
    QuestionValidity,
    RubricCriterion,
    ScoringRubric,
)
from app.tutor.concepts import ConceptPart, is_non_answer, stems
from app.tutor.schemas import CorrectnessState

logger = structlog.get_logger(__name__)

_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _as_part(criterion: RubricCriterion) -> ConceptPart:
    """Read a wire rubric criterion back into something matchable.

    Reuses the Phase 5 matcher rather than reimplementing it, which is what
    keeps negation handled the same way in a quiz as in a lesson: an answer
    that drops the "no" from "no matching row" has reversed the claim, not
    paraphrased it, and both phases have to agree about that.
    """
    return ConceptPart(
        label=criterion.label,
        terms=tuple(criterion.accepted_terms),
        keys=frozenset(criterion.accepted_terms),
        required=frozenset(criterion.required_terms),
        is_essential=criterion.is_required,
    )


def _normalise(text: str) -> str:
    """Safe cleanup of a student's answer.

    Whitespace and case only. The answer is never rewritten into a different
    answer, because anything more would change what is being marked.
    """
    return " ".join(text.lower().split())


# --- deterministic scorers --------------------------------------------------------


def score_multiple_choice(
    question: Question, submission: AnswerSubmission
) -> tuple[float, CorrectnessState]:
    """Marked by identity, never by position.

    The correct option is named by uuid, so a shuffled display cannot change
    the answer key and a client that reorders options cannot mark a student
    wrong for picking the right one.
    """
    correct = set(question.correct_option_uuids)
    chosen = set(submission.selected_option_uuids)
    if not chosen:
        return 0.0, CorrectnessState.NOT_ANSWERED
    if chosen == correct:
        return question.max_score, CorrectnessState.CORRECT
    # Choosing the key plus something else is not a correct answer.
    if chosen & correct:
        return 0.0, CorrectnessState.PARTIALLY_CORRECT
    return 0.0, CorrectnessState.INCORRECT


def score_true_false(
    question: Question, submission: AnswerSubmission
) -> tuple[float, CorrectnessState]:
    """True/false, by option identity or by the word itself."""
    if submission.selected_option_uuids:
        return score_multiple_choice(question, submission)

    said = _normalise(submission.text_answer).strip(" .")
    if said not in {"true", "false", "t", "f", "yes", "no"}:
        return 0.0, CorrectnessState.NOT_ANSWERED if not said else (
            CorrectnessState.UNCLEAR
        )
    said_true = said in {"true", "t", "yes"}
    expected_true = _normalise(question.expected_answer).strip(" .") in {"true", "yes"}
    if said_true == expected_true:
        return question.max_score, CorrectnessState.CORRECT
    return 0.0, CorrectnessState.INCORRECT


def score_ordering(
    question: Question,
    submission: AnswerSubmission,
    policy: AssessmentPolicy,
) -> tuple[float, CorrectnessState]:
    """Marked per position.

    Getting four of five steps in the right place is worth four fifths, not
    nothing: the student has the procedure and one transposition, and marking
    that zero teaches them the question was about luck.
    """
    canonical = [option.uuid for option in question.options]
    submitted = list(submission.ordering)
    if not submitted:
        return 0.0, CorrectnessState.NOT_ANSWERED
    if len(submitted) != len(canonical) or set(submitted) != set(canonical):
        return 0.0, CorrectnessState.UNCLEAR

    correct_positions = sum(
        1 for index, uuid in enumerate(submitted) if canonical[index] == uuid
    )
    if correct_positions == len(canonical):
        return question.max_score, CorrectnessState.CORRECT
    if not policy.scoring.ordering_partial_credit or correct_positions == 0:
        return 0.0, CorrectnessState.INCORRECT

    share = correct_positions / len(canonical)
    return (
        round(question.max_score * share, 4),
        CorrectnessState.PARTIALLY_CORRECT,
    )


def score_matching(
    question: Question,
    submission: AnswerSubmission,
    policy: AssessmentPolicy,
) -> tuple[float, CorrectnessState]:
    """Marked per pair, against the canonical mapping."""
    canonical: dict[str, str] = {}
    for option in question.options:
        if "->" not in option.text:
            continue
        left, right = option.text.split("->", 1)
        canonical[_normalise(left)] = _normalise(right)

    submitted = {
        _normalise(left): _normalise(right)
        for left, right in submission.matches.items()
    }
    if not submitted:
        return 0.0, CorrectnessState.NOT_ANSWERED
    if not canonical:
        return 0.0, CorrectnessState.UNCLEAR

    correct_pairs = sum(
        1 for left, right in canonical.items() if submitted.get(left) == right
    )
    if correct_pairs == len(canonical):
        return question.max_score, CorrectnessState.CORRECT
    if not policy.scoring.matching_partial_credit or correct_pairs == 0:
        return 0.0, CorrectnessState.INCORRECT

    share = correct_pairs / len(canonical)
    return (
        round(question.max_score * share, 4),
        CorrectnessState.PARTIALLY_CORRECT,
    )


def score_numeric(
    question: Question,
    submission: AnswerSubmission,
    policy: AssessmentPolicy,
) -> tuple[float, CorrectnessState]:
    """Compared as a number, within tolerance.

    Tolerance is relative so a question about 0.5 and one about 50,000 behave
    sensibly under the same policy, with an absolute floor so that an expected
    value of zero does not demand exactness no measurement could reach.
    """
    expected_match = _NUMBER.search(question.expected_answer)
    if expected_match is None:
        return 0.0, CorrectnessState.UNCLEAR
    expected = float(expected_match.group())

    given = submission.numeric_answer
    if given is None:
        found = _NUMBER.search(submission.text_answer)
        if found is None:
            return 0.0, (
                CorrectnessState.NOT_ANSWERED
                if not submission.text_answer.strip()
                else CorrectnessState.UNCLEAR
            )
        given = float(found.group())

    tolerance = max(
        abs(expected) * policy.scoring.numeric_relative_tolerance, 1e-9
    )
    if abs(given - expected) <= tolerance:
        return question.max_score, CorrectnessState.CORRECT
    return 0.0, CorrectnessState.INCORRECT


def score_code_output(
    question: Question, submission: AnswerSubmission
) -> tuple[float, CorrectnessState]:
    """A known expected output, compared as text.

    Whitespace and case are normalised because a student typing the right rows
    with different spacing has produced the right output. Nothing beyond that
    is normalised: the content is the answer.
    """
    given = _normalise(submission.text_answer)
    if not given:
        return 0.0, CorrectnessState.NOT_ANSWERED
    if given == _normalise(question.expected_answer):
        return question.max_score, CorrectnessState.CORRECT
    return 0.0, CorrectnessState.INCORRECT


# --- rubric scoring ---------------------------------------------------------------


def score_against_rubric(
    rubric: ScoringRubric,
    answer: str,
    max_score: float,
    policy: AssessmentPolicy,
) -> tuple[float, CorrectnessState, list[CriterionResult], float]:
    """Mark an open answer against the criteria the question was written with.

    Returns the score, the outcome, which criteria were satisfied, and how
    confident the marking is. The criterion results are kept rather than summed
    away because "which part did I miss" is the question a student actually
    asks about a partial mark.
    """
    text = answer.strip()
    if not text or is_non_answer(text):
        return 0.0, CorrectnessState.NOT_ANSWERED, [], 1.0

    answer_keys = stems(text)
    normalised = _normalise(text)

    # A whole answer the rubric accepts outright, for the cases where a short
    # exact answer is the point.
    for accepted in rubric.acceptable_answers:
        if accepted and _normalise(accepted) in normalised:
            return max_score, CorrectnessState.CORRECT, [], 1.0

    results: list[CriterionResult] = []
    earned = 0.0
    required_weight = 0.0
    critical_hit = False

    for criterion in rubric.criteria:
        satisfied = _as_part(criterion).matches(answer_keys)
        results.append(
            CriterionResult(
                label=criterion.label,
                satisfied=satisfied,
                is_critical_error=criterion.is_critical_error,
                weight=criterion.weight,
            )
        )
        if criterion.is_critical_error:
            if satisfied:
                critical_hit = True
            continue
        if criterion.is_required:
            required_weight += criterion.weight
            if satisfied:
                earned += criterion.weight
        elif satisfied:
            # Optional criteria add nothing to the required total but do count
            # towards showing the student what they got right.
            pass

    if required_weight <= 0:
        # Nothing to mark against. Better to say so than to invent a verdict.
        return 0.0, CorrectnessState.UNCLEAR, results, 0.0

    share = earned / required_weight

    if critical_hit and policy.scoring.critical_error_forfeits_credit:
        # The answer contains the right idea and its contradiction. That is a
        # confusion, not a partial understanding.
        return (
            0.0,
            CorrectnessState.INCORRECT,
            results,
            0.9,
        )

    if share >= rubric.full_credit_threshold:
        return max_score, CorrectnessState.CORRECT, results, 1.0

    if (
        rubric.allow_partial_credit
        and policy.scoring.allow_partial_credit
        and share >= rubric.partial_credit_threshold
    ):
        return (
            round(max_score * share, 4),
            CorrectnessState.PARTIALLY_CORRECT,
            results,
            0.85,
        )

    # Nothing matched. A very short answer is a fragment rather than a wrong
    # claim, and asking for more is fairer than marking it.
    if len(answer_keys) < policy.scoring.minimum_judgeable_terms and share == 0:
        return 0.0, CorrectnessState.UNCLEAR, results, 0.3

    confidence = 0.9 if share == 0 else 0.75
    return 0.0, CorrectnessState.INCORRECT, results, confidence


def detect_misconception(
    rubric: ScoringRubric, answer: str, results: list[CriterionResult]
) -> MisconceptionObservation | None:
    """A specific confusion, named only when the rubric anticipated it.

    Reported when a critical-error criterion fired: the question was written
    knowing which neighbouring concept a student might describe instead, and
    they described it. Anything looser would be a guess about somebody's mind
    dressed up as a diagnosis.
    """
    del answer
    for criterion, result in zip(rubric.criteria, results, strict=False):
        if not (criterion.is_critical_error and result.satisfied):
            continue
        return MisconceptionObservation(
            misconception_code=_misconception_code(criterion.label),
            description=f"The answer {criterion.label}.",
            confidence=0.7,
            source_refs=list(criterion.source_refs),
        )
    return None


def _misconception_code(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


# --- the entry point --------------------------------------------------------------


def evaluate(
    question: Question,
    submission: AnswerSubmission,
    policy: AssessmentPolicy | None = None,
) -> QuestionEvaluation:
    """Mark one answer.

    Chooses the cheapest marker that can settle the question. Everything except
    a genuinely open answer is decided by comparison, and even the open case
    uses a rubric rather than a model - so this whole function makes no network
    calls at all today.
    """
    active = policy or get_policy()
    kind = EvaluatorKind.DETERMINISTIC
    criterion_results: list[CriterionResult] = []
    misconceptions: list[MisconceptionObservation] = []
    confidence = 1.0

    if question.question_type is QuestionType.MULTIPLE_CHOICE:
        score, correctness = score_multiple_choice(question, submission)
    elif question.question_type is QuestionType.TRUE_FALSE:
        score, correctness = score_true_false(question, submission)
    elif question.question_type is QuestionType.ORDERING:
        score, correctness = score_ordering(question, submission, active)
    elif question.question_type is QuestionType.MATCHING:
        score, correctness = score_matching(question, submission, active)
    elif question.question_type is QuestionType.NUMERIC:
        score, correctness = score_numeric(question, submission, active)
    elif question.question_type is QuestionType.CODE_OUTPUT:
        score, correctness = score_code_output(question, submission)
    else:
        kind = EvaluatorKind.RUBRIC
        rubric = question.rubric or ScoringRubric()
        score, correctness, criterion_results, confidence = score_against_rubric(
            rubric, submission.text_answer, question.max_score, active
        )
        observed = detect_misconception(
            rubric, submission.text_answer, criterion_results
        )
        if observed is not None:
            misconceptions.append(observed)

    # An answer the marker could not grade is not a zero. It is an absence of
    # information, and recording it as a wrong answer would make evidence out
    # of something nobody judged.
    if confidence < active.scoring.minimum_evaluation_confidence:
        correctness = CorrectnessState.UNCLEAR
        score = 0.0

    evaluation = QuestionEvaluation(
        question_uuid=question.uuid,
        attempt_uuid=submission.attempt_uuid,
        submission_uuid=submission.submission_uuid,
        correctness=correctness,
        raw_score=score,
        max_score=question.max_score,
        criterion_results=criterion_results,
        misconceptions=misconceptions,
        feedback=_feedback(correctness, criterion_results),
        explanation=question.explanation,
        source_refs=list(question.source_refs),
        evaluator=kind,
        evaluation_confidence=round(confidence, 3),
        # A question the gate flagged produces evidence that is flagged too. An
        # answer to a shaky question is shaky evidence however cleanly it was
        # marked.
        evidence_validity=(
            EvidenceValidity.VALID
            if question.validity_status is QuestionValidity.VALIDATED
            else EvidenceValidity.DISPUTED
        ),
        hint_used=submission.hint_used,
        evaluated_at=datetime.now(UTC),
    )

    logger.info(
        "assessments.answer_evaluated",
        question_uuid=str(question.uuid),
        question_type=question.question_type.value,
        evaluator=kind.value,
        correctness=correctness.value,
        score=score,
        max_score=question.max_score,
        confidence=evaluation.evaluation_confidence,
    )
    return evaluation


def _feedback(
    correctness: CorrectnessState, results: list[CriterionResult]
) -> str:
    """What to say about the mark.

    Specific about the answer, silent about the student. Correct parts come
    first, because somebody told first what they got right reads the rest.
    """
    if correctness is CorrectnessState.NOT_ANSWERED:
        return "No answer was given for this question."
    if correctness is CorrectnessState.UNCLEAR:
        return (
            "There was not enough in that answer to mark it. It has not been "
            "counted either way."
        )

    satisfied = [r.label for r in results if r.satisfied and not r.is_critical_error]
    missing = [
        r.label for r in results if not r.satisfied and not r.is_critical_error
    ]
    contradiction = next(
        (r.label for r in results if r.is_critical_error and r.satisfied), ""
    )

    if correctness is CorrectnessState.CORRECT:
        if satisfied:
            return f"Correct - you have {satisfied[0]}."
        return "Correct."

    if contradiction:
        return (
            f"Part of that is right, but the answer also {contradiction}, which "
            f"contradicts it."
        )

    if correctness is CorrectnessState.PARTIALLY_CORRECT:
        have = satisfied[0] if satisfied else "part of it"
        need = missing[0] if missing else "the rest of it"
        return f"You have {have}. Still missing: {need}."

    need = missing[0] if missing else "what it does"
    return f"Not quite. The part to focus on is {need}."


def requires_model(question: Question) -> bool:
    """Whether marking this question could ever need a model.

    False for every deterministic type, which is what the deterministic-first
    rule is measured against. Short answers are marked by rubric today and
    return True, because that is the slot a model evaluator would fill.
    """
    return not question.question_type.is_deterministically_scorable


def evaluator_version() -> str:
    return EVALUATOR_VERSION


def rescore(
    question: Question,
    submission: AnswerSubmission,
    policy: AssessmentPolicy | None = None,
) -> QuestionEvaluation:
    """Mark an answer again, for a rescore after a question was corrected.

    Deliberately the same function with a different name, because a rescore has
    to use identical rules to the original mark. Anything else means two
    students who gave the same answer get different scores depending on when a
    complaint arrived.
    """
    return evaluate(question, submission, policy)


def scored_uuids(evaluations: list[QuestionEvaluation]) -> set[UUID]:
    return {e.question_uuid for e in evaluations}
