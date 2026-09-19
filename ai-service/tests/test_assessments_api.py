"""Assessment endpoint contract and evaluation harness.

Three things here that the unit tests cannot see.

**The routes are authenticated like every other internal route.** Laravel calls
this service and nothing else does, and an assessment endpoint left open is an
answer key left open.

**The shapes round-trip.** Every attempt call hands back a snapshot that has to
come back on the next one. If it cannot survive JSON, nothing works, and it
fails in the middle of somebody's quiz rather than at start-up.

**The golden set is measured, not eyeballed.** The harness runs the whole
fixture set through generation and marking and computes the quality numbers. The
point is not that they are good; it is that they exist and are computed the same
way every time, so that when a model is wired into question phrasing the
regression shows up as a number moving rather than as a student being told their
misconception was right.
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.assessments.attempt import start_attempt
from app.assessments.generation import generate_for_topics
from app.assessments.schemas import (
    AnswerSubmission,
    AttemptSnapshot,
    GenerationStatus,
    Question,
    Quiz,
    QuizGenerationResult,
)
from app.assessments.scoring import evaluate
from app.core.config import get_settings
from app.evaluation.assessments import (
    aggregate,
    blocked_reasons,
    measure_evidence,
    measure_generation,
    measure_scoring,
    no_question_is_ungrounded,
    no_wrong_answer_was_marked_correct,
)
from app.main import app
from app.tutor.schemas import CorrectnessState
from tests.assessment_fixtures import (
    EVALUATION_SET,
    SHORT_ANSWER_CASES,
    evidence_about,
    mcq_question,
    quiz_request,
    short_answer_question,
    topic,
)

ASSESSMENT_ROUTES = [
    "/api/v1/assessments/quizzes/generate",
    "/api/v1/assessments/quizzes/blueprint",
    "/api/v1/assessments/attempts/start",
    "/api/v1/assessments/attempts/questions",
    "/api/v1/assessments/attempts/answers",
    "/api/v1/assessments/attempts/resume",
    "/api/v1/assessments/attempts/complete",
    "/api/v1/assessments/questions/report",
    "/api/v1/assessments/questions/invalidate",
    "/api/v1/assessments/questions/revalidate",
]


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def auth() -> dict[str, str]:
    return {"X-Internal-Key": get_settings().internal_api_key}


def one_quiz(*questions: Question) -> Quiz:
    return Quiz(
        course_uuid=uuid4(),
        student_uuid=uuid4(),
        questions=list(questions) or [mcq_question()],
    )


# --- authentication ---------------------------------------------------------------


@pytest.mark.parametrize("path", ASSESSMENT_ROUTES)
def test_every_route_requires_the_internal_key(client, path) -> None:
    """The frontend never calls this service. Nor does anything else."""
    response = client.post(path, json={})
    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_internal_key"


def test_the_policy_route_requires_the_key_too(client) -> None:
    assert client.get("/api/v1/assessments/policy").status_code == 401


def test_a_wrong_key_is_refused(client) -> None:
    response = client.post(
        "/api/v1/assessments/attempts/start",
        headers={"X-Internal-Key": "not-the-key"},
        json={},
    )
    assert response.status_code == 401


def test_the_policy_route_reports_the_rules_in_force(client, auth) -> None:
    """A question validated last term stays explainable.

    A disputed mark is re-checked against the rules that produced it rather
    than the rules in force when the complaint arrived.
    """
    body = client.get("/api/v1/assessments/policy", headers=auth).json()

    assert body["assessment_policy_version"]
    assert body["generation_version"]
    assert body["validator_version"]
    assert body["evaluator_version"]
    assert 0 < body["minimum_answer_support"] <= 1
    assert 0 < body["minimum_evaluation_confidence"] <= 1
    assert body["critical_error_forfeits_credit"] is True
    assert body["default_counts"]


# --- contract shape ---------------------------------------------------------------


def test_an_attempt_snapshot_round_trips_through_json() -> None:
    """Laravel stores this and sends it back. If it cannot, nothing works."""
    snapshot = start_attempt(one_quiz())

    shipped = AttemptSnapshot.model_validate(snapshot.model_dump(mode="json"))

    assert shipped.attempt_uuid == snapshot.attempt_uuid
    assert shipped.questions == snapshot.questions
    assert shipped.feedback_policy is snapshot.feedback_policy
    assert shipped.assessment_policy_version == snapshot.assessment_policy_version


def test_the_replay_guard_survives_the_round_trip(client, auth) -> None:
    """The guard is only useful if it comes back with the snapshot."""
    question = mcq_question()
    built = one_quiz(question)
    snapshot = start_attempt(built)
    key = next(option for option in question.options if option.is_correct)
    submission = AnswerSubmission(
        attempt_uuid=snapshot.attempt_uuid,
        question_uuid=question.uuid,
        selected_option_uuids=[key.uuid],
    )
    payload = {
        "snapshot": snapshot.model_dump(mode="json"),
        "question": question.model_dump(mode="json"),
        "submission": submission.model_dump(mode="json"),
    }

    first = client.post(
        "/api/v1/assessments/attempts/answers", headers=auth, json=payload
    )
    assert first.status_code == 200
    assert first.json()["outcome"]["duplicate"] is False

    payload["snapshot"] = first.json()["snapshot"]
    retry = client.post(
        "/api/v1/assessments/attempts/answers", headers=auth, json=payload
    )

    assert retry.status_code == 200
    assert retry.json()["outcome"]["duplicate"] is True
    assert retry.json()["outcome"]["evidence_events"] == []


def test_the_questions_endpoint_ships_no_answer_material(client, auth) -> None:
    """The redaction happens here rather than being left to the caller."""
    question = short_answer_question()
    snapshot = start_attempt(one_quiz(question))

    response = client.post(
        "/api/v1/assessments/attempts/questions",
        headers=auth,
        json={
            "snapshot": snapshot.model_dump(mode="json"),
            "questions": [question.model_dump(mode="json")],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["feedback_visible"] is False
    shipped = body["questions"][0]
    assert shipped["expected_answer"] == ""
    assert shipped["rubric"] is None
    assert shipped["explanation"] == ""
    assert shipped["source_refs"] == []
    # And nothing in the raw response body either, not just the parsed fields.
    assert question.expected_answer not in response.text


def test_a_caller_cannot_opt_out_of_the_feedback_policy(client, auth) -> None:
    """`attempt_submitted` is the attempt's state, not a request for access."""
    question = short_answer_question()
    snapshot = start_attempt(one_quiz(question))

    response = client.post(
        "/api/v1/assessments/attempts/questions",
        headers=auth,
        json={
            "snapshot": snapshot.model_dump(mode="json"),
            "questions": [question.model_dump(mode="json")],
            "attempt_submitted": False,
        },
    )

    assert response.json()["questions"][0]["expected_answer"] == ""


def test_the_key_is_released_once_the_attempt_is_submitted(client, auth) -> None:
    question = short_answer_question()
    snapshot = start_attempt(one_quiz(question))

    response = client.post(
        "/api/v1/assessments/attempts/questions",
        headers=auth,
        json={
            "snapshot": snapshot.model_dump(mode="json"),
            "questions": [question.model_dump(mode="json")],
            "attempt_submitted": True,
        },
    )

    body = response.json()
    assert body["feedback_visible"] is True
    assert body["questions"][0]["expected_answer"] == question.expected_answer


def test_the_answers_endpoint_returns_a_record_and_a_student_view(
    client, auth
) -> None:
    """Laravel owns the record, so it is told the real mark.

    `student_view` is the one to forward while `feedback_withheld` is true.
    """
    question = short_answer_question()
    snapshot = start_attempt(one_quiz(question))
    submission = AnswerSubmission(
        attempt_uuid=snapshot.attempt_uuid,
        question_uuid=question.uuid,
        text_answer="rows that match in both tables",
    )

    response = client.post(
        "/api/v1/assessments/attempts/answers",
        headers=auth,
        json={
            "snapshot": snapshot.model_dump(mode="json"),
            "question": question.model_dump(mode="json"),
            "submission": submission.model_dump(mode="json"),
        },
    )

    outcome = response.json()["outcome"]
    assert outcome["feedback_withheld"] is True
    assert outcome["evaluation"]["correctness"] == "correct"
    assert outcome["student_view"]["correctness"] != "correct"
    assert outcome["student_view"]["explanation"] == ""


def test_the_attempt_endpoints_need_no_database(client, auth) -> None:
    """Questions and snapshots arrive in the request; Laravel owns both."""
    question = mcq_question()
    snapshot = start_attempt(one_quiz(question))

    response = client.post(
        "/api/v1/assessments/attempts/resume",
        headers=auth,
        json={"snapshot": snapshot.model_dump(mode="json")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answered_count"] == 0
    assert body["remaining_question_uuids"] == [str(question.uuid)]


def test_the_blueprint_endpoint_shows_the_shape_before_paying_for_it(
    client, auth
) -> None:
    request = quiz_request()

    response = client.post(
        "/api/v1/assessments/quizzes/blueprint",
        headers=auth,
        json=request.model_dump(mode="json"),
    )

    assert response.status_code == 200
    blueprint = response.json()["blueprint"]
    assert blueprint["slots"]
    assert blueprint["question_count"] > 0


def test_completing_an_attempt_returns_a_result_and_no_verdict(
    client, auth
) -> None:
    question = mcq_question()
    built = one_quiz(question)
    snapshot = start_attempt(built)
    key = next(option for option in question.options if option.is_correct)
    evaluation = evaluate(
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=question.uuid,
            selected_option_uuids=[key.uuid],
        ),
    )

    response = client.post(
        "/api/v1/assessments/attempts/complete",
        headers=auth,
        json={
            "snapshot": snapshot.model_dump(mode="json"),
            "quiz": built.model_dump(mode="json"),
            "evaluations": [evaluation.model_dump(mode="json")],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["raw_score"] == 1.0
    assert body["max_score"] == 1.0
    assert not any("mastery" in name for name in body)


def test_a_malformed_request_is_rejected_before_any_work(client, auth) -> None:
    response = client.post(
        "/api/v1/assessments/attempts/start",
        headers=auth,
        json={"quiz": {"course_uuid": "not-a-uuid"}},
    )
    assert response.status_code == 422


def test_a_question_round_trips_with_its_citations() -> None:
    question = short_answer_question()

    shipped = Question.model_validate(question.model_dump(mode="json"))

    assert shipped.source_refs == question.source_refs
    assert shipped.rubric == question.rubric
    assert shipped.validator_version == question.validator_version


# --- job handler ------------------------------------------------------------------


def test_the_quiz_generation_job_is_registered() -> None:
    from app.core.enums import JobType
    from app.jobs import handlers  # noqa: F401 - registers the handler
    from app.jobs.worker import get_handler

    assert get_handler(JobType.QUIZ_GENERATION) is not None


def test_the_quiz_generation_job_rejects_a_missing_request() -> None:
    """A job with no payload fails fast and permanently rather than retrying."""
    from datetime import UTC, datetime

    from app.core.enums import JobState, JobType
    from app.core.schemas import JobStatus
    from app.jobs.handlers import handle_quiz_generation
    from app.jobs.worker import JobFailure

    job = JobStatus(
        job_uuid=uuid4(),
        job_type=JobType.QUIZ_GENERATION,
        state=JobState.RUNNING,
        course_uuid=uuid4(),
        correlation_id="trace-1",
        payload={},
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )

    with pytest.raises(JobFailure) as raised:
        handle_quiz_generation(job)
    assert raised.value.retryable is False


# --- the evaluation harness -------------------------------------------------------


def run_the_golden_set() -> list[tuple[QuizGenerationResult, object]]:
    """Generate a quiz for every entry in the dataset."""
    runs = []
    for _label, title, sources, siblings in EVALUATION_SET:
        subject = topic(title, siblings=siblings)
        evidence = evidence_about(title, *sources)
        outcome = generate_for_topics(
            quiz_request(topics=[subject]), {subject.topic_uuid: evidence}
        )
        runs.append((outcome, evidence))
    return runs


def test_the_generation_metrics_are_computed_over_the_whole_dataset() -> None:
    metrics = measure_generation(run_the_golden_set()).as_dict()

    assert metrics["topics"] == len(EVALUATION_SET)
    assert metrics["questions_accepted"] > 0
    assert 0.0 <= metrics["acceptance_rate"] <= 1.0
    assert 0.0 <= metrics["blocked_rate"] <= 1.0
    assert 0.0 <= metrics["blueprint_fulfilment"] <= 1.0
    assert metrics["type_distribution"]
    assert metrics["skill_distribution"]


def test_no_published_question_is_ungrounded() -> None:
    """The grounding invariant, as the number it is measured by.

    Zero is the only acceptable value, and it is zero by construction today:
    every candidate is read out of a sentence rather than written.
    """
    metrics = measure_generation(run_the_golden_set())

    assert metrics.unsupported_question_rate == 0.0
    assert metrics.uncited_question_rate == 0.0


def test_every_generated_question_cites_its_source() -> None:
    questions = [
        question
        for outcome, _ in run_the_golden_set()
        if outcome.quiz
        for question in outcome.quiz.questions
    ]

    assert questions
    assert no_question_is_ungrounded(questions)


def test_the_thin_material_cases_are_reported_as_gaps_not_generated() -> None:
    """A high blocked rate describes a thin course, not a broken generator.

    Tuning it down is exactly how a product starts inventing questions.
    """
    reasons = blocked_reasons([outcome for outcome, _ in run_the_golden_set()])

    assert reasons
    assert GenerationStatus.INSUFFICIENT_ASSESSMENT_EVIDENCE.value in reasons
    assert GenerationStatus.MISSING_SOURCE_COVERAGE.value in reasons
    assert GenerationStatus.BLOCKED_LOW_CONFIDENCE.value in reasons


def test_the_scoring_metrics_agree_with_the_golden_verdicts() -> None:
    question = short_answer_question()
    graded = [
        (
            evaluate(
                question,
                AnswerSubmission(
                    attempt_uuid=uuid4(),
                    question_uuid=question.uuid,
                    text_answer=text,
                ),
            ),
            expected,
        )
        for _label, text, expected in SHORT_ANSWER_CASES
    ]

    metrics = measure_scoring(graded)

    assert metrics.answers == len(SHORT_ANSWER_CASES)
    assert metrics.agreement_rate == 1.0


def test_no_wrong_answer_in_the_golden_set_was_marked_correct() -> None:
    """The one metric with a fixed target.

    A false positive tells a student their misconception is understanding, and
    nothing later in the product contradicts it.
    """
    question = short_answer_question()
    graded = [
        (
            evaluate(
                question,
                AnswerSubmission(
                    attempt_uuid=uuid4(),
                    question_uuid=question.uuid,
                    text_answer=text,
                ),
            ),
            expected,
        )
        for _label, text, expected in SHORT_ANSWER_CASES
    ]

    assert no_wrong_answer_was_marked_correct(graded)
    assert measure_scoring(graded).false_positive_rate == 0.0


def test_the_deterministic_share_is_measured_rather_than_assumed() -> None:
    """A claim nobody measures quietly stops being true."""
    question = mcq_question()
    key = next(option for option in question.options if option.is_correct)
    graded = [
        (
            evaluate(
                question,
                AnswerSubmission(
                    attempt_uuid=uuid4(),
                    question_uuid=question.uuid,
                    selected_option_uuids=[key.uuid],
                ),
            ),
            CorrectnessState.CORRECT.value,
        )
    ]

    metrics = measure_scoring(graded)

    assert metrics.deterministic_share == 1.0
    assert metrics.model_share == 0.0


def test_the_evidence_metrics_describe_what_phase_eight_would_receive() -> None:
    from app.assessments.attempt import submit_answer

    question = mcq_question()
    snapshot = start_attempt(one_quiz(question))
    key = next(option for option in question.options if option.is_correct)
    _, outcome = submit_answer(
        snapshot,
        question,
        AnswerSubmission(
            attempt_uuid=snapshot.attempt_uuid,
            question_uuid=question.uuid,
            selected_option_uuids=[key.uuid],
        ),
    )

    metrics = measure_evidence(outcome.evidence_events)

    assert metrics.events == 1
    assert metrics.valid == 1
    assert metrics.invalid_evidence_rate == 0.0
    assert metrics.strong_share == 1.0


def test_aggregating_runs_recomputes_rates_from_the_totals() -> None:
    """A mean of rates weights a one-question topic like an eight-question one."""
    runs = run_the_golden_set()
    halves = [measure_generation(runs[:6]), measure_generation(runs[6:])]

    rolled = aggregate(halves)
    together = measure_generation(runs).as_dict()

    assert rolled["topics"] == together["topics"]
    assert rolled["questions_accepted"] == together["questions_accepted"]
    assert rolled["acceptance_rate"] == together["acceptance_rate"]


def test_the_metrics_record_no_question_text_and_no_student_answers() -> None:
    """A metrics table is where a private answer gets kept for years by
    accident."""
    question = short_answer_question()
    graded = [
        (
            evaluate(
                question,
                AnswerSubmission(
                    attempt_uuid=uuid4(),
                    question_uuid=question.uuid,
                    text_answer="a distinctive sentence a student wrote",
                ),
            ),
            CorrectnessState.INCORRECT.value,
        )
    ]

    reported = str(measure_scoring(graded).as_dict()) + str(
        measure_generation(run_the_golden_set()).as_dict()
    )

    assert "a distinctive sentence a student wrote" not in reported
    assert question.prompt not in reported
    assert question.expected_answer not in reported
