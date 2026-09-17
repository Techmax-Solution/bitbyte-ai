"""Tests for the job queue, worker dispatch and retry semantics."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.core.enums import JobState, JobType
from app.core.schemas import JobStatus
from app.jobs.store import InMemoryJobStore
from app.jobs.worker import (
    _HANDLERS,
    HandlerResult,
    JobFailure,
    process_job,
    register_handler,
    run_worker,
)


@pytest.fixture
def store() -> InMemoryJobStore:
    return InMemoryJobStore()


@pytest.fixture(autouse=True)
def restore_handlers():
    """Keep handler registrations from leaking between tests."""
    original = dict(_HANDLERS)
    yield
    _HANDLERS.clear()
    _HANDLERS.update(original)


def make_job(
    job_type: JobType = JobType.DOCUMENT_PROCESSING, **payload
) -> JobStatus:
    now = datetime.now(timezone.utc)
    return JobStatus(
        job_uuid=uuid4(),
        job_type=job_type,
        state=JobState.QUEUED,
        course_uuid=uuid4(),
        correlation_id="corr-test-1",
        payload=payload,
        created_at=now,
        updated_at=now,
        result=None,
        error=None,
    )


def test_enqueue_then_claim_marks_job_running(store: InMemoryJobStore) -> None:
    job = make_job()
    store.enqueue(job)

    claimed = store.claim()

    assert claimed is not None
    assert claimed.state is JobState.RUNNING
    assert claimed.attempts == 1


def test_claim_returns_none_when_queue_empty(store: InMemoryJobStore) -> None:
    assert store.claim() is None


def test_cancelled_job_is_skipped_not_run(store: InMemoryJobStore) -> None:
    """A job cancelled while queued must never execute."""
    job = make_job()
    store.enqueue(job)
    store.save(job.model_copy(update={"state": JobState.CANCELLED}))

    assert store.claim() is None


def test_successful_handler_marks_job_succeeded(store: InMemoryJobStore) -> None:
    @register_handler(JobType.QUIZ_GENERATION)
    def _ok(job: JobStatus) -> HandlerResult:
        return HandlerResult(data={"questions": 5})

    job = make_job(JobType.QUIZ_GENERATION)
    store.enqueue(job)
    claimed = store.claim()

    finished = process_job(claimed, store)

    assert finished.state is JobState.SUCCEEDED
    assert finished.result == {"questions": 5}


def test_partial_result_is_a_success_state(store: InMemoryJobStore) -> None:
    """Partial extraction is honest incompleteness, not failure (PRD 07)."""

    @register_handler(JobType.DOCUMENT_PROCESSING)
    def _partial(job: JobStatus) -> HandlerResult:
        return HandlerResult(data={"unreadable_pages": [3, 4]}, partial=True)

    job = make_job()
    store.enqueue(job)
    claimed = store.claim()

    finished = process_job(claimed, store)

    assert finished.state is JobState.PARTIAL
    assert finished.error is None
    assert finished.is_terminal


def test_non_retryable_failure_fails_immediately(store: InMemoryJobStore) -> None:
    """An unreadable file must not burn three attempts."""
    calls = []

    @register_handler(JobType.DOCUMENT_PROCESSING)
    def _bad_file(job: JobStatus) -> HandlerResult:
        calls.append(1)
        raise JobFailure(code="empty_pdf", retryable=False)

    job = make_job()
    store.enqueue(job)
    run_worker(store, max_jobs=5)

    assert len(calls) == 1
    stored = store.get(job.job_uuid)
    assert stored.state is JobState.FAILED
    assert stored.error.code == "empty_pdf"
    assert stored.error.retryable is False


def test_retryable_failure_is_requeued_until_max_attempts(
    store: InMemoryJobStore,
) -> None:
    calls = []

    @register_handler(JobType.DOCUMENT_PROCESSING)
    def _flaky(job: JobStatus) -> HandlerResult:
        calls.append(1)
        raise JobFailure(code="model_timeout", retryable=True)

    job = make_job()
    store.enqueue(job)
    run_worker(store, max_jobs=10)

    # Default job_max_attempts is 3.
    assert len(calls) == 3
    stored = store.get(job.job_uuid)
    assert stored.state is JobState.FAILED
    assert stored.attempts == 3


def test_retryable_failure_can_succeed_on_second_attempt(
    store: InMemoryJobStore,
) -> None:
    calls = []

    @register_handler(JobType.DOCUMENT_PROCESSING)
    def _recovers(job: JobStatus) -> HandlerResult:
        calls.append(1)
        if len(calls) == 1:
            raise JobFailure(code="model_timeout", retryable=True)
        return HandlerResult(data={"ok": True})

    job = make_job()
    store.enqueue(job)
    run_worker(store, max_jobs=10)

    stored = store.get(job.job_uuid)
    assert stored.state is JobState.SUCCEEDED
    assert stored.error is None


def test_unexpected_exception_does_not_crash_worker(store: InMemoryJobStore) -> None:
    @register_handler(JobType.DOCUMENT_PROCESSING)
    def _explodes(job: JobStatus) -> HandlerResult:
        raise ValueError("boom")

    job = make_job()
    store.enqueue(job)
    processed = run_worker(store, max_jobs=10)

    assert processed >= 1
    stored = store.get(job.job_uuid)
    assert stored.state is JobState.FAILED
    assert stored.error.code == "internal_error"
    # The raw exception message must not leak into the user-safe error.
    assert "boom" not in (stored.error.detail or "")


def test_missing_handler_fails_job_cleanly(store: InMemoryJobStore) -> None:
    _HANDLERS.clear()
    job = make_job(JobType.MOCK_GENERATION)
    store.enqueue(job)
    claimed = store.claim()

    finished = process_job(claimed, store)

    assert finished.state is JobState.FAILED
    assert finished.error.code == "no_handler_registered"


def test_worker_processes_multiple_jobs(store: InMemoryJobStore) -> None:
    @register_handler(JobType.FLASHCARD_GENERATION)
    def _ok(job: JobStatus) -> HandlerResult:
        return HandlerResult(data={})

    for _ in range(3):
        store.enqueue(make_job(JobType.FLASHCARD_GENERATION))

    assert run_worker(store, max_jobs=10) == 3


def test_handler_receives_its_payload(store: InMemoryJobStore) -> None:
    """The payload Laravel submits must reach the handler.

    Regression test: JobStatus originally dropped `payload`, so every handler
    saw an empty input and failed at runtime while the suite stayed green.
    """
    seen = {}

    @register_handler(JobType.DOCUMENT_PROCESSING)
    def _capture(job: JobStatus) -> HandlerResult:
        seen.update(job.payload)
        return HandlerResult(data={})

    store.enqueue(make_job(material_uuid="mat-42"))
    run_worker(store, max_jobs=1)

    assert seen == {"material_uuid": "mat-42"}
