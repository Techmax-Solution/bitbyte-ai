"""Running a mock exam.

A mock is a quiz with a timer, a wider blueprint and a mode - so it runs on
Phase 7's attempt machinery rather than a second copy. The question order, the
option order and the replay guard are the same mechanism, and a parallel one
would be a second place to get idempotency wrong.

What this adds is the three things an ordinary quiz does not have.

**A timer with a stated policy.** Server-authoritative wall clock from the
moment it started. A dropped connection does not stop it, because the
alternative - pausing whenever a student's wifi wobbles - is both exploitable
and impossible to reason about afterwards. The policy is written down here so
nobody has to infer it from behaviour during an exam.

**A mode that changes what the evidence is worth.** A guided mock with hints and
a timed independent one are different demonstrations. Phase 8 has to be able to
tell them apart, so the mode travels with every observation.

**No feedback before submission.** In a simulation, correctness, expected
answers and explanations all wait. A mock that told you as you went would be a
quiz, and its evidence would mean something else entirely.

Accessibility accommodations are applied from explicit settings only. Nothing
here infers anything about anybody from how they answer.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import structlog

from app.assessments.attempt import redact, start_attempt
from app.assessments.attempt import submit_answer as mark_answer
from app.assessments.schemas import (
    AnswerSubmission,
    AttemptSnapshot,
    EvaluationOutcome,
    FeedbackPolicy,
    Question,
    Quiz,
)
from app.revision.policy import RevisionPolicyConfig, get_policy
from app.revision.schemas import MockAttemptSnapshot, MockExamBlueprint, MockMode

logger = structlog.get_logger(__name__)


def start(
    blueprint: MockExamBlueprint,
    questions: Sequence[Question],
    mock_uuid: UUID | None = None,
    attempt_uuid: UUID | None = None,
    extra_time_seconds: int = 0,
    hints_permitted: bool | None = None,
    now: datetime | None = None,
    policy: RevisionPolicyConfig | None = None,
) -> tuple[MockAttemptSnapshot, AttemptSnapshot]:
    """Freeze a mock for one student.

    Returns both snapshots: the mock's own timing and mode, and Phase 7's
    attempt state. Both travel to Laravel and both come back on every later
    call, exactly as every other stateful surface in this service works.

    `extra_time_seconds` and `hints_permitted` come from configured
    accommodations. They are passed in rather than decided here: this service
    has no business inferring who needs them.
    """
    del policy
    moment = now or datetime.now(UTC)

    quiz = Quiz(
        uuid=blueprint.uuid,
        course_uuid=blueprint.course_uuid,
        student_uuid=blueprint.student_uuid,
        assessment_type=blueprint.to_quiz_blueprint().assessment_type,
        questions=list(questions),
        # A simulation reveals nothing until it is over, whatever the mode.
        feedback_policy=FeedbackPolicy.NONE_UNTIL_SUBMISSION,
        time_limit_seconds=(
            blueprint.duration_minutes * 60 if blueprint.duration_minutes else None
        ),
        topic_uuids=list(blueprint.topic_uuids),
        course_map_version=blueprint.course_map_version,
        source_snapshot=blueprint.source_snapshot,
    )

    attempt = start_attempt(
        quiz, student_uuid=blueprint.student_uuid, attempt_uuid=attempt_uuid
    )

    allows_hints = (
        blueprint.mode.allows_hints if hints_permitted is None else hints_permitted
    )

    mock = MockAttemptSnapshot(
        mock_uuid=mock_uuid or uuid4(),
        blueprint_uuid=blueprint.uuid,
        attempt_uuid=attempt.attempt_uuid,
        student_uuid=blueprint.student_uuid,
        course_uuid=blueprint.course_uuid,
        assessment_uuid=blueprint.assessment_uuid,
        mode=blueprint.mode,
        duration_seconds=(
            blueprint.duration_minutes * 60
            if blueprint.duration_minutes and blueprint.mode is not MockMode.UNTIMED
            else None
        ),
        started_at=moment,
        extra_time_seconds=extra_time_seconds,
        hints_permitted=allows_hints,
        question_count=len(questions),
        marks_total=blueprint.marks_total,
        scope_coverage=blueprint.scope_coverage,
        source_snapshot=blueprint.source_snapshot,
    )

    logger.info(
        "revision.mock_started",
        mock_uuid=str(mock.mock_uuid),
        course_uuid=str(blueprint.course_uuid),
        mode=blueprint.mode.value,
        questions=len(questions),
        duration_seconds=mock.duration_seconds,
        scope_coverage=blueprint.scope_coverage,
    )
    return mock, attempt


def elapsed_seconds(mock: MockAttemptSnapshot, now: datetime | None = None) -> int:
    """How long the mock has been running, by the wall clock.

    Measured from `started_at`, not accumulated from activity. A student who
    closed the laptop for twenty minutes has used twenty minutes, which is what
    an exam hall would say too.
    """
    if mock.started_at is None:
        return 0
    moment = now or datetime.now(UTC)
    end = mock.submitted_at or moment
    return max(0, int((end - mock.started_at).total_seconds()) - mock.paused_seconds)


def remaining_seconds(
    mock: MockAttemptSnapshot, now: datetime | None = None
) -> int | None:
    """Time left, or None where the mode has no limit."""
    limit = mock.effective_duration_seconds
    if limit is None:
        return None
    return max(0, limit - elapsed_seconds(mock, now))


def is_expired(mock: MockAttemptSnapshot, now: datetime | None = None) -> bool:
    """Whether the time has run out.

    Reported, never acted on. Laravel owns submission: it holds the canonical
    attempt and is the only place that can decide a paper is finished. This
    service saying so would be a second authority on the same fact.
    """
    left = remaining_seconds(mock, now)
    return left is not None and left <= 0


def deadline(mock: MockAttemptSnapshot) -> datetime | None:
    """When the mock is due, as an absolute moment.

    Absolute rather than a countdown, so a client that reconnects computes the
    same answer as one that never disconnected.
    """
    limit = mock.effective_duration_seconds
    if limit is None or mock.started_at is None:
        return None
    return mock.started_at + timedelta(seconds=limit + mock.paused_seconds)


def deliver(
    question: Question, attempt: AttemptSnapshot, mock: MockAttemptSnapshot
) -> Question:
    """One question, as the student may see it during the mock.

    Everything that reveals an answer is stripped until submission. Phase 7
    already does this correctly, so it is called rather than reimplemented -
    "remember to strip the answer key" is the kind of rule that gets followed
    everywhere except one endpoint.
    """
    del mock
    return redact(question, attempt, revealed=False)


def submit_answer(
    mock: MockAttemptSnapshot,
    attempt: AttemptSnapshot,
    question: Question,
    submission: AnswerSubmission,
    now: datetime | None = None,
) -> tuple[AttemptSnapshot, EvaluationOutcome]:
    """Record one answer during a mock.

    Marked immediately and reported to nobody: the outcome's `student_view` is
    stripped because the feedback policy is `none_until_submission`. Marking now
    rather than at the end means an interrupted mock has already banked what it
    can.

    Idempotent on the submission uuid, through Phase 7's guard. A retry after a
    dropped connection is recognised rather than counted twice.
    """
    del now
    if submission.hint_used and not mock.hints_permitted:
        # A hint that the mode does not allow is not recorded as one. The mode
        # is the contract the evidence is weighed against, and letting a client
        # set it would let a guided attempt claim independent evidence.
        submission = submission.model_copy(update={"hint_used": False})

    return mark_answer(attempt, question, submission)


def submission_summary(
    attempt: AttemptSnapshot, mock: MockAttemptSnapshot
) -> dict[str, int]:
    """What the student is about to hand in.

    Shown before final submission so nobody submits eight unanswered questions
    by accident.
    """
    answered = len(attempt.answered_question_uuids)
    return {
        "answered_count": answered,
        "unanswered_count": max(0, mock.question_count - answered),
        "total_questions": mock.question_count,
    }


def finish(
    mock: MockAttemptSnapshot, now: datetime | None = None
) -> MockAttemptSnapshot:
    """Close a mock, once.

    Returns the snapshot unchanged if it was already submitted, so a retried
    submission cannot move the finishing time or produce a second result.
    """
    if mock.submitted_at is not None:
        return mock

    moment = now or datetime.now(UTC)
    finished = mock.model_copy(update={"submitted_at": moment})

    logger.info(
        "revision.mock_submitted",
        mock_uuid=str(mock.mock_uuid),
        mode=mock.mode.value,
        elapsed_seconds=elapsed_seconds(finished, moment),
        question_count=mock.question_count,
    )
    return finished


def resume(
    mock: MockAttemptSnapshot, attempt: AttemptSnapshot, now: datetime | None = None
) -> tuple[MockAttemptSnapshot, list[UUID], int | None]:
    """Pick up an interrupted mock.

    Nothing already answered is repeated and the question order is unchanged.
    The clock is not rewound: it has been running, which is the policy stated
    when the mock began and the only one that is not exploitable.

    Returns the mock, what is left to answer, and the time remaining - which may
    be zero, in which case the paper is over and Laravel decides what happens.
    """
    moment = now or datetime.now(UTC)
    left = remaining_seconds(mock, moment)

    logger.info(
        "revision.mock_resumed",
        mock_uuid=str(mock.mock_uuid),
        answered=len(attempt.answered_question_uuids),
        remaining=len(attempt.remaining_question_uuids),
        seconds_left=left,
    )
    return mock, attempt.remaining_question_uuids, left


def may_reuse_question(
    question_uuid: UUID,
    last_seen_at: datetime | None,
    now: datetime | None = None,
    policy: RevisionPolicyConfig | None = None,
) -> bool:
    """Whether a question may appear in another mock yet.

    Sitting the same paper twice measures memory of the paper. A gap is enough
    to make reuse meaningful again, which is cheaper than generating a fresh
    bank every time and more honest than pretending the second attempt is new
    evidence.
    """
    del question_uuid
    active = policy or get_policy()
    if last_seen_at is None:
        return True
    moment = now or datetime.now(UTC)
    days = (moment - last_seen_at).total_seconds() / 86400.0
    return days >= active.mock.question_reuse_days
