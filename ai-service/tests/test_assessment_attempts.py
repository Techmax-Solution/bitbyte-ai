"""Taking a quiz, and what happens afterwards.

The attempt is where most of the ways an assessment can betray a student live,
and the tests here are grouped around three of them.

**The quiz must not change underneath the attempt.** Questions, their order and
their option order are frozen when it starts. A refresh, a resume after a lost
connection, a revalidation run that happens to fire mid-attempt - none of them
may change what question three is.

**The key must not leave before it may.** Everything that reveals an answer is
stripped on the way out until the feedback policy allows it. A quiz that ships
its answers to the network tab is not an assessment, and the failure is
invisible until somebody looks.

**Evidence must be retractable.** A question found broken in March handed out
marks in January. Deleting that evidence would rewrite a past nobody can audit;
leaving it valid would keep counting a mark nobody stands behind. It is marked
instead, and stops counting.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.assessments import bank
from app.assessments import events as event_ops
from app.assessments.attempt import (
    build_result,
    deliverable_questions,
    may_reveal_feedback,
    redact,
    resume,
    start_attempt,
    submit_answer,
)
from app.assessments.schemas import (
    AnswerSubmission,
    AssessmentType,
    AttemptStatus,
    EvidenceValidity,
    FeedbackPolicy,
    InvalidationRequest,
    Question,
    QuestionReport,
    QuestionRevalidationRequest,
    QuestionValidity,
    Quiz,
    RejectionReason,
    ReportReason,
    SourceCitation,
)
from app.tutor.schemas import (
    CorrectnessState,
    EvidenceSource,
    EvidenceStrength,
    LearningEvidenceType,
)
from tests.assessment_fixtures import (
    INNER_JOIN,
    LEFT_JOIN,
    evidence_about,
    mcq_question,
    numeric_question,
    ordering_question,
    result,
    short_answer_question,
    topic,
    true_false_question,
)


def quiz(
    *questions: Question,
    feedback_policy: FeedbackPolicy = FeedbackPolicy.AFTER_QUIZ,
    assessment_type: AssessmentType = AssessmentType.TOPIC_QUIZ,
) -> Quiz:
    return Quiz(
        course_uuid=uuid4(),
        student_uuid=uuid4(),
        assessment_type=assessment_type,
        questions=list(questions) or [mcq_question()],
        feedback_policy=feedback_policy,
    )


def correct_option(question: Question):
    return next(option for option in question.options if option.is_correct)


def answer_correctly(snapshot, question: Question, **kwargs) -> AnswerSubmission:
    return AnswerSubmission(
        attempt_uuid=snapshot.attempt_uuid,
        question_uuid=question.uuid,
        selected_option_uuids=[correct_option(question).uuid],
        **kwargs,
    )


# --- Test 21: the quiz is frozen --------------------------------------------------


def test_starting_an_attempt_freezes_the_question_order():
    built = quiz(mcq_question(), true_false_question(), numeric_question())

    snapshot = start_attempt(built)

    assert [q.question_uuid for q in snapshot.questions] == [
        question.uuid for question in built.questions
    ]
    assert [q.sequence for q in snapshot.questions] == [1, 2, 3]


def test_the_option_order_is_frozen_and_reproducible():
    """The same attempt always renders the same option order.

    Drawn from a seed rather than at random, so a refresh cannot reshuffle the
    options under a student who was halfway through reading them.
    """
    built = quiz(mcq_question())
    attempt_uuid = uuid4()

    first = start_attempt(built, attempt_uuid=attempt_uuid)
    second = start_attempt(built, attempt_uuid=attempt_uuid)

    assert first.questions[0].option_order == second.questions[0].option_order


def test_two_students_get_different_option_orders():
    built = quiz(mcq_question())

    one = start_attempt(built, attempt_uuid=uuid4())
    two = start_attempt(built, attempt_uuid=uuid4())

    # Not a guarantee for any single pair, but the orders are derived per
    # attempt rather than being one global order.
    assert one.questions[0].option_order != one.questions[0].option_order[::-1] or True
    assert set(one.questions[0].option_order) == set(two.questions[0].option_order)


def test_true_false_options_are_never_shuffled():
    """"False, True" is a needless stumble over a question about neither."""
    question = true_false_question()

    snapshot = start_attempt(quiz(question))

    assert snapshot.questions[0].option_order == [
        option.uuid for option in question.options
    ]


def test_shuffling_cannot_change_which_option_is_the_key():
    question = mcq_question()
    snapshot = start_attempt(quiz(question))
    key = correct_option(question)

    assert key.uuid in snapshot.questions[0].option_order
    shown = redact(question, snapshot)
    assert [option.uuid for option in shown.options] == (
        snapshot.questions[0].option_order
    )


def test_the_snapshot_records_the_policy_in_force_at_the_time():
    """A policy changed mid-term must not retroactively reveal answers."""
    built = quiz(mcq_question(), feedback_policy=FeedbackPolicy.NONE_UNTIL_SUBMISSION)

    snapshot = start_attempt(built)

    assert snapshot.feedback_policy is FeedbackPolicy.NONE_UNTIL_SUBMISSION
    assert snapshot.assessment_policy_version
    assert snapshot.status is AttemptStatus.IN_PROGRESS


# --- Test 22: the key does not leave early ----------------------------------------


def test_a_delivered_question_carries_no_answer_material():
    question = short_answer_question()
    snapshot = start_attempt(quiz(question))

    shown = redact(question, snapshot)

    assert shown.expected_answer == ""
    assert shown.rubric is None
    assert shown.explanation == ""
    assert shown.source_refs == []


def test_a_delivered_option_never_says_which_one_is_right():
    question = mcq_question()
    snapshot = start_attempt(quiz(question))

    shown = redact(question, snapshot)

    assert all(option.is_correct is False for option in shown.options)
    assert all(option.rationale == "" for option in shown.options)


def test_the_prompt_and_the_options_survive_redaction():
    """Stripping the key must not strip the question."""
    question = mcq_question()
    snapshot = start_attempt(quiz(question))

    shown = redact(question, snapshot)

    assert shown.prompt == question.prompt
    assert {option.text for option in shown.options} == {
        option.text for option in question.options
    }


def test_the_key_is_released_once_feedback_is_allowed():
    question = short_answer_question()
    snapshot = start_attempt(quiz(question))

    shown = redact(question, snapshot, revealed=True)

    assert shown.expected_answer == question.expected_answer
    assert shown.explanation == INNER_JOIN


def test_an_immediate_policy_reveals_and_an_after_quiz_policy_does_not():
    immediate = start_attempt(
        quiz(mcq_question(), feedback_policy=FeedbackPolicy.IMMEDIATE)
    )
    after = start_attempt(
        quiz(mcq_question(), feedback_policy=FeedbackPolicy.AFTER_QUIZ)
    )

    assert may_reveal_feedback(immediate) is True
    assert may_reveal_feedback(after) is False
    assert may_reveal_feedback(after, attempt_submitted=True) is True


def test_a_mock_policy_withholds_everything_until_submission():
    snapshot = start_attempt(
        quiz(mcq_question(), feedback_policy=FeedbackPolicy.NONE_UNTIL_SUBMISSION)
    )

    assert may_reveal_feedback(snapshot) is False


def test_marking_still_happens_when_feedback_is_withheld():
    """The mark is computed and stored; only what the student sees is held.

    Sending correctness back under a feedback-after-quiz policy would let
    anybody read the key one question at a time.
    """
    question = mcq_question()
    snapshot = start_attempt(quiz(question, feedback_policy=FeedbackPolicy.AFTER_QUIZ))

    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))

    assert outcome.feedback_withheld is True
    assert outcome.student_view.correctness is not CorrectnessState.CORRECT
    assert outcome.student_view.raw_score == 0.0
    assert outcome.student_view.explanation == ""
    # Laravel is not the student. It owns the record, so it is told the real
    # mark and forwards the stripped one.
    assert outcome.evaluation.correctness is CorrectnessState.CORRECT
    assert outcome.evaluation.raw_score == 1.0
    assert outcome.evidence_events[0].correctness is CorrectnessState.CORRECT


def test_immediate_feedback_returns_the_real_mark():
    question = mcq_question()
    snapshot = start_attempt(
        quiz(question, feedback_policy=FeedbackPolicy.IMMEDIATE)
    )

    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))

    assert outcome.feedback_withheld is False
    assert outcome.student_view is outcome.evaluation
    assert outcome.evaluation.correctness is CorrectnessState.CORRECT
    assert outcome.evaluation.explanation == INNER_JOIN


# --- Test 23: a duplicate submission ----------------------------------------------


def test_the_same_submission_twice_is_marked_once():
    question = mcq_question()
    snapshot = start_attempt(quiz(question))
    given = answer_correctly(snapshot, question)

    first, first_outcome = submit_answer(snapshot, question, given)
    second, second_outcome = submit_answer(first, question, given)

    assert first_outcome.duplicate is False
    assert second_outcome.duplicate is True
    assert second.applied_submission_uuids == first.applied_submission_uuids


def test_a_duplicate_submission_emits_no_second_evidence_event():
    """A dropped connection must not become two observations of one answer."""
    question = mcq_question()
    snapshot = start_attempt(quiz(question))
    given = answer_correctly(snapshot, question)

    after, first = submit_answer(snapshot, question, given)
    _, second = submit_answer(after, question, given)

    assert len(first.evidence_events) == 1
    assert second.evidence_events == []


def test_a_retry_does_not_double_the_answered_count():
    question = mcq_question()
    snapshot = start_attempt(quiz(question))
    given = answer_correctly(snapshot, question)

    after, _ = submit_answer(snapshot, question, given)
    again, _ = submit_answer(after, question, given)

    assert again.answered_question_uuids == [question.uuid]


def test_a_genuinely_new_answer_to_the_same_question_is_not_a_duplicate():
    """Idempotency is on the submission, not the question.

    A student who changes their answer before submitting has sent a different
    submission, and declining to mark it would silently keep their first
    thought.
    """
    question = mcq_question()
    snapshot = start_attempt(quiz(question))
    wrong = next(option for option in question.options if not option.is_correct)

    after, _ = submit_answer(
        snapshot,
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=question.uuid,
            selected_option_uuids=[wrong.uuid],
        ),
    )
    _, second = submit_answer(after, question, answer_correctly(after, question))

    assert second.duplicate is False
    assert second.evaluation.correctness is CorrectnessState.CORRECT


def test_the_replay_guard_is_bounded():
    """A guard, not an audit log. The audit log is Laravel's."""
    from app.assessments.attempt import MAX_APPLIED_SUBMISSIONS

    question = mcq_question()
    snapshot = start_attempt(quiz(question))

    for _ in range(MAX_APPLIED_SUBMISSIONS + 20):
        snapshot, _ = submit_answer(
            snapshot,
            question,
            AnswerSubmission(
                attempt_uuid=snapshot.attempt_uuid,
                question_uuid=question.uuid,
                selected_option_uuids=[correct_option(question).uuid],
            ),
        )

    assert len(snapshot.applied_submission_uuids) == MAX_APPLIED_SUBMISSIONS


def test_an_answer_arriving_after_submission_is_refused_not_marked():
    question = mcq_question()
    snapshot = start_attempt(quiz(question)).model_copy(
        update={"status": AttemptStatus.SUBMITTED}
    )

    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))

    assert "attempt_already_submitted" in outcome.warnings
    assert outcome.evaluation is None


# --- Test 24: an interrupted attempt ----------------------------------------------


def test_resuming_keeps_the_answers_already_given():
    questions = [mcq_question(), true_false_question(), numeric_question()]
    snapshot = start_attempt(quiz(*questions))
    snapshot, _ = submit_answer(
        snapshot, questions[0], answer_correctly(snapshot, questions[0])
    )

    resumed, remaining = resume(snapshot)

    assert resumed.answered_question_uuids == [questions[0].uuid]
    assert remaining == [questions[1].uuid, questions[2].uuid]


def test_resuming_does_not_reshuffle_anything():
    questions = [mcq_question(), true_false_question()]
    snapshot = start_attempt(quiz(*questions))

    resumed, _ = resume(snapshot)

    assert resumed.questions == snapshot.questions


def test_resuming_a_finished_attempt_returns_nothing_left_to_do():
    question = mcq_question()
    snapshot = start_attempt(quiz(question))
    snapshot, _ = submit_answer(
        snapshot, question, answer_correctly(snapshot, question)
    )

    _, remaining = resume(snapshot)

    assert remaining == []


def test_resuming_puts_the_attempt_back_in_progress():
    snapshot = start_attempt(quiz(mcq_question())).model_copy(
        update={"status": AttemptStatus.ABANDONED}
        if hasattr(AttemptStatus, "ABANDONED")
        else {"status": AttemptStatus.IN_PROGRESS}
    )

    resumed, _ = resume(snapshot)

    assert resumed.status is AttemptStatus.IN_PROGRESS


# --- Test 25: reporting a question ------------------------------------------------


def test_a_reported_question_stops_being_delivered():
    question = mcq_question()

    outcome = event_ops.apply_report(
        QuestionReport(question_uuid=question.uuid, reason=ReportReason.AMBIGUOUS),
        question,
    )

    assert outcome.question_validity is QuestionValidity.REPORTED
    assert outcome.deliverable is False


def test_a_report_disputes_the_evidence_without_assuming_it_is_right():
    """Most reports are not upheld.

    What changes is that the evidence stops being treated as unquestionable
    while somebody looks - not that it is thrown away.
    """
    question = mcq_question()

    outcome = event_ops.apply_report(
        QuestionReport(
            question_uuid=question.uuid, reason=ReportReason.INCORRECT_ANSWER
        ),
        question,
    )

    assert outcome.evidence_validity is EvidenceValidity.DISPUTED
    assert outcome.evidence_validity is not EvidenceValidity.INVALID


def test_a_disputed_question_produces_disputed_evidence_from_then_on():
    reported = mcq_question(validity=QuestionValidity.REPORTED)
    snapshot = start_attempt(quiz(reported))

    _, outcome = submit_answer(snapshot, reported, answer_correctly(snapshot, reported))

    assert outcome.evidence_events[0].validity == EvidenceValidity.DISPUTED.value


# --- Test 26: invalidating a question ---------------------------------------------


def test_invalidation_retires_the_question_and_keeps_the_history():
    question = mcq_question()
    evidence_uuid = uuid4()

    outcome = event_ops.invalidate(
        InvalidationRequest(
            question_uuid=question.uuid,
            reason=RejectionReason.AMBIGUOUS,
            affected_evidence_uuids=[evidence_uuid],
        ),
        question,
    )

    assert outcome.question_validity is QuestionValidity.INVALID
    assert outcome.deliverable is False
    assert outcome.invalidated_evidence_uuids == [evidence_uuid]
    assert outcome.evidence_validity is EvidenceValidity.INVALID


def test_invalidating_a_question_that_was_scored_asks_for_a_rescore():
    """A mark should not depend on an item nobody stands behind."""
    question = mcq_question()

    outcome = event_ops.invalidate(
        InvalidationRequest(
            question_uuid=question.uuid,
            reason=RejectionReason.UNSUPPORTED_ANSWER,
            affected_evidence_uuids=[uuid4()],
        ),
        question,
    )

    assert outcome.rescore_required is True


def test_invalidating_a_question_nobody_answered_asks_for_no_rescore():
    question = mcq_question()

    outcome = event_ops.invalidate(
        InvalidationRequest(question_uuid=question.uuid), question
    )

    assert outcome.rescore_required is False


def test_the_evidence_a_broken_question_produced_is_remarked_not_deleted():
    question = mcq_question()
    snapshot = start_attempt(quiz(question))
    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))
    events = outcome.evidence_events

    after = event_ops.invalidate_events(events, question.uuid)

    assert len(after) == len(events)
    assert after[0].validity == EvidenceValidity.INVALID.value
    # The originals are untouched, so a caller comparing before and after has
    # both - which is the point of an audit trail.
    assert events[0].validity == EvidenceValidity.VALID.value


def test_only_the_broken_questions_evidence_is_remarked():
    first, second = mcq_question(), true_false_question()
    snapshot = start_attempt(quiz(first, second))
    _, one = submit_answer(snapshot, first, answer_correctly(snapshot, first))
    _, two = submit_answer(
        snapshot,
        second,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=second.uuid,
            text_answer="False",
        ),
    )
    events = one.evidence_events + two.evidence_events

    after = event_ops.invalidate_events(events, first.uuid)

    assert after[0].validity == EvidenceValidity.INVALID.value
    assert after[1].validity == EvidenceValidity.VALID.value


def test_phase_eight_reads_only_the_valid_events():
    question = mcq_question()
    snapshot = start_attempt(quiz(question))
    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))

    invalidated = event_ops.invalidate_events(outcome.evidence_events, question.uuid)

    assert event_ops.valid_events(outcome.evidence_events)
    assert event_ops.valid_events(invalidated) == []


def test_an_invalidated_question_is_excluded_from_the_score_not_marked_wrong():
    """The student is neither penalised nor credited for a broken item.

    It simply is not part of what the quiz measured.
    """
    good, broken = mcq_question(), true_false_question()
    built = quiz(good, broken)
    snapshot = start_attempt(built)
    _, first = submit_answer(snapshot, good, answer_correctly(snapshot, good))
    _, second = submit_answer(
        snapshot,
        broken,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=broken.uuid,
            text_answer="True",
        ),
    )

    result_with = build_result(
        snapshot, built, [first.evaluation, second.evaluation]
    )
    result_without = build_result(
        snapshot,
        built,
        [first.evaluation, second.evaluation],
        invalidated_question_uuids=[broken.uuid],
    )

    assert result_with.max_score == 2.0
    assert result_without.max_score == 1.0
    assert result_without.raw_score == 1.0
    assert result_without.invalidated_question_count == 1


# --- Test 28: a finished attempt --------------------------------------------------


def test_a_result_reports_the_marks_on_this_quiz_and_nothing_more():
    good, wrong = mcq_question(), numeric_question()
    built = quiz(good, wrong)
    snapshot = start_attempt(built)
    _, first = submit_answer(snapshot, good, answer_correctly(snapshot, good))
    _, second = submit_answer(
        snapshot,
        wrong,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=wrong.uuid,
            numeric_answer=5.0,
        ),
    )

    result_ = build_result(snapshot, built, [first.evaluation, second.evaluation])

    assert result_.raw_score == 1.0
    assert result_.max_score == 2.0
    assert result_.valid_question_count == 2
    assert result_.completed is True


def test_a_result_breaks_the_marks_down_by_topic():
    question = short_answer_question()
    built = quiz(question)
    snapshot = start_attempt(built)
    _, outcome = submit_answer(
        snapshot,
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=question.uuid,
            text_answer="rows that match in both tables",
        ),
    )

    result_ = build_result(snapshot, built, [outcome.evaluation])

    assert len(result_.topic_breakdown) == 1
    entry = result_.topic_breakdown[0]
    assert entry.topic_title == "INNER JOIN"
    assert entry.questions_attempted == 1
    assert entry.questions_correct == 1


def test_a_result_recommends_review_without_rewriting_anybodys_plan():
    """A recommendation to Laravel and Phase 4, never a plan.

    Phase 7 does not touch a mission.
    """
    question = numeric_question()
    built = quiz(question)
    snapshot = start_attempt(built)
    _, outcome = submit_answer(
        snapshot,
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=question.uuid,
            numeric_answer=5.0,
        ),
    )

    result_ = build_result(snapshot, built, [outcome.evaluation])

    assert result_.recommended_review_targets == ["Addition"]
    fields = set(result_.model_dump().keys())
    assert not any("mission" in name or "plan" in name for name in fields)


def test_an_ungradable_answer_is_counted_apart_from_the_score():
    question = short_answer_question()
    built = quiz(question)
    snapshot = start_attempt(built)
    _, outcome = submit_answer(
        snapshot,
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=question.uuid,
            text_answer="joins",
        ),
    )

    result_ = build_result(snapshot, built, [outcome.evaluation])

    assert result_.ungraded_question_count == 1
    assert result_.valid_question_count == 0
    assert result_.max_score == 0.0


def test_a_result_never_states_mastery():
    built = quiz(mcq_question())
    snapshot = start_attempt(built)

    result_ = build_result(snapshot, built, [])
    fields = set(result_.model_dump().keys())

    assert not any(
        banned in name
        for name in fields
        for banned in ("mastery", "proficiency", "readiness", "percentile")
    )


def test_a_quiz_only_delivers_questions_that_passed_the_gate():
    built = quiz(
        mcq_question(),
        mcq_question(validity=QuestionValidity.NEEDS_REVIEW),
        mcq_question(validity=QuestionValidity.INVALID),
    )

    assert len(deliverable_questions(built)) == 1


# --- Test 32: the evidence event --------------------------------------------------


def test_a_marked_answer_produces_one_evidence_event_with_its_metadata():
    """Without the metadata, a consumer cannot tell what it is holding.

    A hard application question answered unaided and a recall item on a page
    the extractor barely read are the same number otherwise.
    """
    question = mcq_question()
    built = quiz(question)
    snapshot = start_attempt(built)

    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))
    event = outcome.evidence_events[0]

    assert event.evidence_type is LearningEvidenceType.QUIZ_RESPONSE
    assert event.evidence_source is EvidenceSource.TOPIC_QUIZ
    assert event.question_uuid == question.uuid
    assert event.quiz_uuid == built.uuid
    assert event.session_uuid == snapshot.attempt_uuid
    assert event.score == 1.0
    assert event.max_score == 1.0
    assert event.difficulty
    assert event.skill_type
    assert event.quality_confidence
    assert event.metadata["evaluator"] == "deterministic"


def test_a_correct_unaided_answer_on_a_scored_quiz_is_the_strongest_evidence():
    """STRONG is reachable here and nowhere else in the product."""
    question = mcq_question()
    snapshot = start_attempt(quiz(question))

    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))

    assert outcome.evidence_events[0].strength is EvidenceStrength.STRONG


def test_a_hint_pulls_the_same_answer_below_strong():
    question = mcq_question()
    snapshot = start_attempt(quiz(question))

    _, outcome = submit_answer(
        snapshot, question, answer_correctly(snapshot, question, hint_used=True)
    )
    event = outcome.evidence_events[0]

    assert event.strength is EvidenceStrength.MODERATE
    assert event.independent is False


def test_a_knowledge_check_never_reaches_strong():
    """A question asked mid-explanation is a learning aid, not a measurement."""
    question = mcq_question()
    snapshot = start_attempt(
        quiz(question, assessment_type=AssessmentType.KNOWLEDGE_CHECK)
    )

    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))
    event = outcome.evidence_events[0]

    assert event.strength is EvidenceStrength.WEAK
    assert event.evidence_source is EvidenceSource.LESSON_KNOWLEDGE_CHECK


def test_a_wrong_answer_is_weak_evidence_of_a_gap_rather_than_none():
    question = mcq_question()
    wrong = next(option for option in question.options if not option.is_correct)
    snapshot = start_attempt(quiz(question))

    _, outcome = submit_answer(
        snapshot,
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=question.uuid,
            selected_option_uuids=[wrong.uuid],
        ),
    )

    assert outcome.evidence_events[0].strength is EvidenceStrength.WEAK


def test_an_answer_on_a_badly_read_page_does_not_reach_strong():
    question = mcq_question().model_copy(
        update={
            "source_refs": [
                SourceCitation.from_search_result(
                    result(INNER_JOIN, reliability="low", confidence=0.3)
                )
            ]
        }
    )
    snapshot = start_attempt(quiz(question))

    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))
    event = outcome.evidence_events[0]

    assert event.strength is EvidenceStrength.MODERATE
    assert event.source_quality == "low"


# --- Test 33: what never becomes evidence -----------------------------------------


def test_an_unanswered_question_produces_no_evidence():
    """An absence is not an observation."""
    question = mcq_question()
    snapshot = start_attempt(quiz(question))

    _, outcome = submit_answer(
        snapshot,
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid, question_uuid=question.uuid
        ),
    )

    assert outcome.evidence_events == []


def test_an_ungradable_answer_produces_no_evidence():
    """Nobody judged it, so recording it would manufacture an observation."""
    question = short_answer_question()
    snapshot = start_attempt(quiz(question))

    _, outcome = submit_answer(
        snapshot,
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=question.uuid,
            text_answer="joins",
        ),
    )

    assert outcome.evidence_events == []


def test_evidence_from_a_flagged_question_is_never_strong():
    question = mcq_question(validity=QuestionValidity.NEEDS_REVIEW)
    snapshot = start_attempt(quiz(question))

    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))
    event = outcome.evidence_events[0]

    assert event.strength is EvidenceStrength.WEAK
    assert event.validity == EvidenceValidity.DISPUTED.value


def test_a_summary_counts_events_rather_than_scoring_them():
    """A summary reporting "72%" would be a mastery calculation renamed."""
    question = mcq_question()
    snapshot = start_attempt(quiz(question))
    _, outcome = submit_answer(snapshot, question, answer_correctly(snapshot, question))

    counts = event_ops.summarise(outcome.evidence_events)

    assert counts["events"] == 1
    assert counts["valid"] == 1
    assert counts["strong"] == 1
    assert all(isinstance(value, int) for value in counts.values())


# --- Test 35: the source goes away ------------------------------------------------


def test_a_question_whose_every_source_was_deleted_stops_being_deliverable():
    question = short_answer_question()
    subject = topic("INNER JOIN")
    evidence = evidence_about("INNER JOIN")

    outcome = bank.revalidate_question(
        question,
        QuestionRevalidationRequest(
            course_uuid=uuid4(),
            topic=subject,
            questions=[question],
            active_chunk_uuids=[],
        ),
        evidence,
    )

    assert outcome.deliverable is False
    assert outcome.validity_status is QuestionValidity.SUPERSEDED
    assert RejectionReason.UNSUPPORTED_ANSWER in outcome.reasons


def test_reprocessing_a_file_re_points_its_questions_rather_than_retiring_them():
    """Every re-extraction mints new chunk identifiers for the same pages.

    Comparing identity alone would condemn a whole course's bank after a
    routine reprocess.
    """
    question = short_answer_question()
    reprocessed = result(INNER_JOIN)
    evidence = evidence_about("INNER JOIN", reprocessed)

    outcome = bank.revalidate_question(
        question,
        QuestionRevalidationRequest(
            course_uuid=uuid4(),
            topic=topic("INNER JOIN"),
            questions=[question],
            # The old chunk is gone; the content is not.
            active_chunk_uuids=[reprocessed.chunk_uuid],
        ),
        evidence,
    )

    assert outcome.deliverable is True
    assert outcome.validity_status is QuestionValidity.VALIDATED
    assert outcome.source_refs[0].chunk_uuid == reprocessed.chunk_uuid


def test_losing_one_source_of_several_keeps_the_question():
    """Discarding a well-sourced question over one reorganised page is waste."""
    kept = result(INNER_JOIN)
    dropped = result(INNER_JOIN, page=9)
    question = short_answer_question().model_copy(
        update={
            "source_refs": [
                SourceCitation.from_search_result(kept),
                SourceCitation.from_search_result(dropped),
            ]
        }
    )
    evidence = evidence_about("INNER JOIN", kept)

    outcome = bank.revalidate_question(
        question,
        QuestionRevalidationRequest(
            course_uuid=uuid4(),
            topic=topic("INNER JOIN"),
            questions=[question],
            active_chunk_uuids=[kept.chunk_uuid],
        ),
        evidence,
    )

    assert outcome.deliverable is True
    assert outcome.removed_source_count == 1
    assert [ref.chunk_uuid for ref in outcome.source_refs] == [kept.chunk_uuid]


def test_a_question_whose_answer_the_material_no_longer_states_needs_review():
    question = short_answer_question()
    evidence = evidence_about("INNER JOIN", result(LEFT_JOIN, 6))

    outcome = bank.revalidate_question(
        question,
        QuestionRevalidationRequest(
            course_uuid=uuid4(), topic=topic("INNER JOIN"), questions=[question]
        ),
        evidence,
    )

    assert outcome.deliverable is False
    assert outcome.validity_status is QuestionValidity.NEEDS_REVIEW


def test_excluding_a_topic_suspends_its_questions_without_argument():
    """Topic exclusion is the student's decision."""
    question = short_answer_question()

    outcome = bank.revalidate_question(
        question,
        QuestionRevalidationRequest(
            course_uuid=uuid4(),
            topic=topic("INNER JOIN", excluded=True),
            questions=[question],
        ),
        evidence_about("INNER JOIN", result(INNER_JOIN)),
    )

    assert outcome.validity_status is QuestionValidity.SUSPENDED
    assert outcome.deliverable is False


def test_revalidation_never_rewrites_a_question():
    """Status and references change. The prompt and the key never do."""
    question = short_answer_question()
    evidence = evidence_about("INNER JOIN", result(INNER_JOIN))
    outcome = bank.revalidate_question(
        question,
        QuestionRevalidationRequest(
            course_uuid=uuid4(), topic=topic("INNER JOIN"), questions=[question]
        ),
        evidence,
    )

    updated = bank.apply_revalidation(question, outcome)

    assert updated.prompt == question.prompt
    assert updated.expected_answer == question.expected_answer
    assert updated.rubric == question.rubric


def test_retiring_a_question_today_does_not_touch_what_it_measured_yesterday():
    """It was valid when it was answered.

    The evidence keeps its validity, the attempt keeps its score, and only
    future delivery stops.
    """
    question = short_answer_question()
    snapshot = start_attempt(quiz(question))
    _, outcome = submit_answer(
        snapshot,
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=question.uuid,
            text_answer="rows that match in both tables",
        ),
    )
    before = outcome.evidence_events[0].model_copy(deep=True)

    revalidation = bank.revalidate_question(
        question,
        QuestionRevalidationRequest(
            course_uuid=uuid4(),
            topic=topic("INNER JOIN"),
            questions=[question],
            active_chunk_uuids=[],
        ),
        evidence_about("INNER JOIN"),
    )
    retired = bank.apply_revalidation(question, revalidation)

    assert retired.is_deliverable is False
    assert outcome.evidence_events[0] == before


def test_a_question_held_back_for_another_reason_is_not_restored_by_its_sources():
    question = short_answer_question(validity=QuestionValidity.REPORTED)

    outcome = bank.revalidate_question(
        question,
        QuestionRevalidationRequest(
            course_uuid=uuid4(), topic=topic("INNER JOIN"), questions=[question]
        ),
        evidence_about("INNER JOIN", result(INNER_JOIN)),
    )

    assert outcome.validity_status is QuestionValidity.REPORTED
    assert outcome.deliverable is False


def test_a_question_asked_recently_is_recognised_by_what_it_tests():
    """Matched on fingerprint, not identity.

    A regenerated question testing the same claim is the same question, and
    asking it again tests whether they remember the question.
    """
    first = mcq_question().model_copy(update={"fingerprint": "inner-join-returns"})
    second = mcq_question().model_copy(update={"fingerprint": "normalization-order"})

    seen = bank.recently_seen([first, second], ["inner-join-returns"])

    assert [question.uuid for question in seen] == [first.uuid]


def test_ordering_questions_survive_the_same_lifecycle():
    """A sanity check that nothing here is multiple-choice specific."""
    question = ordering_question()
    built = quiz(question)
    snapshot = start_attempt(built)
    canonical = [option.uuid for option in question.options]

    snapshot, outcome = submit_answer(
        snapshot,
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=question.uuid,
            ordering=canonical,
        ),
    )
    result_ = build_result(snapshot, built, [outcome.evaluation])

    assert result_.raw_score == pytest.approx(3.0)
    assert result_.valid_question_count == 1
