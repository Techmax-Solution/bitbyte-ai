"""Running an attempt.

Start, answer, resume, finish - and the two rules that make a quiz trustworthy
while it is being taken.

**The quiz does not change underneath the student.** When an attempt starts,
the questions, their order and the order of their options are frozen into a
snapshot. Nothing is regenerated mid-attempt, and a question revalidated or
reshuffled while somebody is halfway through would mean they answered a
different quiz from the one being marked. A refresh is safe by construction:
question three stays question three, and option B stays option B.

**Answer material does not leave before it may.** The expected answer, the
rubric and which option is correct all live on the question because marking
needs them, and all three are stripped from anything a client sees until the
feedback policy allows it. A quiz that reveals its key to the network tab is
not an assessment.

Idempotency is the third thing, and it works the same way as everywhere else in
this service: the caller chooses a `submission_uuid` before sending, the
applied ones travel on the snapshot, and a retry is recognised rather than
marked twice. Marking twice would double a score and emit two observations of
one event, which is the shape a dropped connection takes.

Nothing here computes mastery. A quiz result is a fact about a quiz.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from uuid import UUID, uuid4

import structlog

from app.assessments.events import build_evidence_event
from app.assessments.policy import AssessmentPolicy, get_policy
from app.assessments.schemas import (
    AnswerSubmission,
    AttemptQuestion,
    AttemptSnapshot,
    AttemptStatus,
    EvaluationOutcome,
    EvidenceValidity,
    FeedbackPolicy,
    MisconceptionObservation,
    Question,
    QuestionEvaluation,
    QuestionOption,
    QuestionValidity,
    Quiz,
    QuizResult,
    TopicBreakdown,
)
from app.assessments.scoring import evaluate
from app.tutor.schemas import CorrectnessState

logger = structlog.get_logger(__name__)

# How many applied submission identifiers travel with a snapshot.
MAX_APPLIED_SUBMISSIONS = 200


def _shuffled(option_uuids: list[UUID], seed: str) -> list[UUID]:
    """A stable display order for one question's options.

    Derived from a seed rather than drawn at random, so the order is fixed for
    the life of the attempt and reproducible afterwards. Storing "the answer is
    option A" would make shuffling impossible; ordering by a hash of the seed
    and the option's identity makes it free.
    """
    return sorted(
        option_uuids,
        key=lambda uuid: hashlib.sha256(f"{seed}:{uuid}".encode()).hexdigest(),
    )


def start_attempt(
    quiz: Quiz,
    student_uuid: UUID | None = None,
    attempt_uuid: UUID | None = None,
    shuffle: bool = True,
) -> AttemptSnapshot:
    """Freeze the quiz for one student.

    The snapshot is what the attempt is marked against, so it records the
    policy in force as well as the questions: a feedback policy changed
    mid-term must not retroactively reveal answers in an attempt already under
    way.
    """
    attempt = attempt_uuid or uuid4()
    seed = str(attempt)

    questions: list[AttemptQuestion] = []
    for index, question in enumerate(quiz.questions, start=1):
        option_uuids = [option.uuid for option in question.options]
        order = (
            _shuffled(option_uuids, f"{seed}:{question.uuid}")
            if shuffle and question.question_type.value != "true_false"
            # True/false reads wrongly shuffled: "False, True" is a needless
            # stumble over a question that is not about reading order.
            else option_uuids
        )
        questions.append(
            AttemptQuestion(
                question_uuid=question.uuid, sequence=index, option_order=order
            )
        )

    snapshot = AttemptSnapshot(
        attempt_uuid=attempt,
        quiz_uuid=quiz.uuid,
        student_uuid=student_uuid or quiz.student_uuid,
        course_uuid=quiz.course_uuid,
        questions=questions,
        feedback_policy=quiz.feedback_policy,
        assessment_type=quiz.assessment_type,
        time_limit_seconds=quiz.time_limit_seconds,
        course_map_version=quiz.course_map_version,
        source_snapshot=quiz.source_snapshot,
        started_at=datetime.now(UTC),
        status=AttemptStatus.IN_PROGRESS,
    )

    logger.info(
        "assessments.attempt_started",
        attempt_uuid=str(snapshot.attempt_uuid),
        quiz_uuid=str(quiz.uuid),
        questions=len(questions),
        feedback_policy=quiz.feedback_policy.value,
    )
    return snapshot


def redact(
    question: Question,
    snapshot: AttemptSnapshot,
    revealed: bool = False,
) -> Question:
    """The question as a client may see it.

    Strips the expected answer, the rubric, the per-option correctness and the
    explanation until the feedback policy allows them. Called on the way out
    rather than left to the caller, because "remember to strip the answer key"
    is the kind of instruction that gets followed everywhere except one
    endpoint.
    """
    if revealed or snapshot.feedback_policy.reveals_before_submission:
        may_reveal = revealed
    else:
        may_reveal = False

    if may_reveal:
        return question

    order = snapshot.order_for(question.uuid)
    options = list(question.options)
    if order:
        by_uuid = {option.uuid: option for option in options}
        options = [by_uuid[uuid] for uuid in order if uuid in by_uuid]

    return question.model_copy(
        update={
            "expected_answer": "",
            "rubric": None,
            "explanation": "",
            "options": [
                QuestionOption(
                    uuid=option.uuid,
                    text=option.text,
                    is_correct=False,
                    rationale="",
                    source_refs=[],
                )
                for option in options
            ],
            # Source references are answer material for a question whose
            # answer is a quoted sentence, so they wait too.
            "source_refs": [],
        }
    )


def may_reveal_feedback(
    snapshot: AttemptSnapshot, attempt_submitted: bool = False
) -> bool:
    """Whether marking results may be shown yet."""
    policy = snapshot.feedback_policy
    if policy is FeedbackPolicy.IMMEDIATE:
        return True
    return attempt_submitted


def submit_answer(
    snapshot: AttemptSnapshot,
    question: Question,
    submission: AnswerSubmission,
    policy: AssessmentPolicy | None = None,
) -> tuple[AttemptSnapshot, EvaluationOutcome]:
    """Mark one answer, once.

    Returns the snapshot unchanged with `duplicate` set when the submission has
    already been applied. That is a success, not an error: the caller retried
    and the service declined to score the same answer twice.
    """
    active = policy or get_policy()

    if submission.submission_uuid in snapshot.applied_submission_uuids:
        logger.info(
            "assessments.submission_duplicate_ignored",
            attempt_uuid=str(snapshot.attempt_uuid),
            submission_uuid=str(submission.submission_uuid),
        )
        return snapshot, EvaluationOutcome(duplicate=True)

    if snapshot.status in {AttemptStatus.SUBMITTED, AttemptStatus.COMPLETED}:
        return snapshot, EvaluationOutcome(
            duplicate=False,
            warnings=["attempt_already_submitted"],
        )

    evaluation = evaluate(question, submission, active)

    applied = [*snapshot.applied_submission_uuids, submission.submission_uuid]
    answered = list(snapshot.answered_question_uuids)
    if submission.question_uuid not in answered:
        answered.append(submission.question_uuid)

    updated = snapshot.model_copy(
        update={
            "applied_submission_uuids": applied[-MAX_APPLIED_SUBMISSIONS:],
            "answered_question_uuids": answered,
        }
    )

    events = []
    # An ungradable answer is not evidence. Nobody judged it, and recording it
    # as a wrong answer would manufacture an observation out of an absence.
    if evaluation.is_gradable and evaluation.correctness is not (
        CorrectnessState.NOT_ANSWERED
    ):
        events.append(
            build_evidence_event(snapshot, question, evaluation, policy=active)
        )

    withheld = not may_reveal_feedback(snapshot)
    outcome = EvaluationOutcome(
        # The record Laravel persists, and the view it may forward. They differ
        # only while the feedback policy says the answer stays hidden.
        evaluation=evaluation,
        student_view=_withhold(evaluation) if withheld else evaluation,
        evidence_events=events,
        feedback_withheld=withheld,
    )

    logger.info(
        "assessments.answer_submitted",
        attempt_uuid=str(snapshot.attempt_uuid),
        question_uuid=str(question.uuid),
        correctness=evaluation.correctness.value,
        evaluator=evaluation.evaluator.value,
        feedback_withheld=withheld,
        events=len(events),
    )
    return updated, outcome


def _withhold(evaluation: QuestionEvaluation) -> QuestionEvaluation:
    """The evaluation with everything that reveals the answer removed.

    The mark is computed and stored; what the student sees is that their answer
    was recorded. Sending the correctness back under a feedback-after-quiz
    policy would let anybody read the key one question at a time.
    """
    return evaluation.model_copy(
        update={
            "correctness": CorrectnessState.NOT_ANSWERED
            if evaluation.correctness is CorrectnessState.NOT_ANSWERED
            else CorrectnessState.UNCLEAR,
            "raw_score": 0.0,
            "criterion_results": [],
            "misconceptions": [],
            "feedback": "Your answer has been saved.",
            "explanation": "",
            "source_refs": [],
        }
    )


def resume(snapshot: AttemptSnapshot) -> tuple[AttemptSnapshot, list[UUID]]:
    """Pick up an interrupted attempt.

    Nothing already submitted is repeated and nothing is lost: the answers are
    Laravel's, and what comes back is the part of the quiz never reached, in
    the order it was frozen in.
    """
    remaining = snapshot.remaining_question_uuids
    updated = snapshot.model_copy(update={"status": AttemptStatus.IN_PROGRESS})

    logger.info(
        "assessments.attempt_resumed",
        attempt_uuid=str(snapshot.attempt_uuid),
        answered=len(snapshot.answered_question_uuids),
        remaining=len(remaining),
    )
    return updated, remaining


def build_result(
    snapshot: AttemptSnapshot,
    quiz: Quiz,
    evaluations: list[QuestionEvaluation],
    evidence_events: list | None = None,
    invalidated_question_uuids: list[UUID] | None = None,
) -> QuizResult:
    """Assemble the result of a finished attempt.

    Invalidated questions are excluded from the score rather than marked wrong.
    A student who answered a broken question should not be penalised for it,
    and should not be credited for it either - it simply is not part of what
    the quiz measured.
    """
    excluded = set(invalidated_question_uuids or [])
    by_uuid = {question.uuid: question for question in quiz.questions}

    raw = 0.0
    maximum = 0.0
    valid = 0
    ungraded = 0
    breakdown: dict[UUID | None, TopicBreakdown] = {}
    misconceptions: list[MisconceptionObservation] = []
    review_targets: list[str] = []
    source_refs = []

    for evaluation in evaluations:
        question = by_uuid.get(evaluation.question_uuid)
        if question is None:
            continue
        if evaluation.question_uuid in excluded:
            continue
        if evaluation.evidence_validity is EvidenceValidity.INVALID:
            continue

        if not evaluation.is_gradable:
            ungraded += 1
            continue

        valid += 1
        raw += evaluation.raw_score
        maximum += evaluation.max_score
        misconceptions.extend(evaluation.misconceptions)
        source_refs.extend(evaluation.source_refs)

        key = question.topic_uuid
        entry = breakdown.get(key) or TopicBreakdown(
            topic_uuid=key, topic_title=question.topic_title
        )
        breakdown[key] = entry.model_copy(
            update={
                "questions_attempted": entry.questions_attempted + 1,
                "questions_correct": entry.questions_correct
                + (1 if evaluation.correctness is CorrectnessState.CORRECT else 0),
                "raw_score": entry.raw_score + evaluation.raw_score,
                "max_score": entry.max_score + evaluation.max_score,
                "misconception_codes": sorted(
                    {
                        *entry.misconception_codes,
                        *[m.misconception_code for m in evaluation.misconceptions],
                    }
                ),
            }
        )

        if evaluation.correctness is not CorrectnessState.CORRECT:
            target = question.topic_title or str(question.topic_uuid)
            if target and target not in review_targets:
                review_targets.append(target)

    result = QuizResult(
        attempt_uuid=snapshot.attempt_uuid,
        quiz_uuid=quiz.uuid,
        student_uuid=snapshot.student_uuid,
        raw_score=round(raw, 4),
        max_score=round(maximum, 4),
        question_count=len(quiz.questions),
        valid_question_count=valid,
        invalidated_question_count=len(excluded),
        ungraded_question_count=ungraded,
        question_results=list(evaluations),
        topic_breakdown=list(breakdown.values()),
        misconceptions=misconceptions,
        evidence_events=list(evidence_events or []),
        source_refs=source_refs[:10],
        # A recommendation to Laravel and Phase 4, never a plan. Phase 7 does
        # not rewrite anybody's mission.
        recommended_review_targets=review_targets,
        completed=True,
    )

    logger.info(
        "assessments.attempt_completed",
        attempt_uuid=str(snapshot.attempt_uuid),
        score=result.raw_score,
        max_score=result.max_score,
        valid_questions=valid,
        ungraded=ungraded,
        invalidated=len(excluded),
        review_targets=len(review_targets),
    )
    return result


def deliverable_questions(quiz: Quiz) -> list[Question]:
    """The questions in a quiz that may actually be shown.

    Checked at delivery as well as at composition, because a question can be
    invalidated between a quiz being built and a student opening it.
    """
    return [
        question
        for question in quiz.questions
        if question.validity_status is QuestionValidity.VALIDATED
    ]
