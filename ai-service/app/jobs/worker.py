"""Job worker.

Pulls jobs from the store, dispatches them to a registered handler, and records
the outcome. Handlers are registered per JobType; each phase adds its own.

Two behaviours worth noting, because they are contract commitments rather than
implementation details:

- A handler may return PARTIAL. That is a success state meaning some of the work
  succeeded and the rest is honestly reported as incomplete, e.g. a PDF where
  three pages were unreadable.
- Only errors explicitly marked retryable are retried. An unreadable file is not
  retryable and must fail fast rather than burn three attempts.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import structlog

from app.core.config import get_settings
from app.core.enums import JobState, JobType
from app.core.schemas import JobError, JobStatus
from app.jobs.store import JobStore

logger = structlog.get_logger(__name__)


class JobFailure(Exception):
    """Raised by a handler to fail a job with a user-safe code.

    `code` is stable and displayable; it must never contain student material.
    """

    def __init__(self, code: str, detail: str | None = None, retryable: bool = False):
        super().__init__(code)
        self.code = code
        self.detail = detail
        self.retryable = retryable


class HandlerResult:
    """Outcome of a handler.

    `partial` signals that the work succeeded incompletely and the gaps are
    described in the result payload.
    """

    def __init__(self, data: dict[str, Any], partial: bool = False) -> None:
        self.data = data
        self.partial = partial


Handler = Callable[[JobStatus], HandlerResult]

_HANDLERS: dict[JobType, Handler] = {}


def register_handler(job_type: JobType) -> Callable[[Handler], Handler]:
    """Register the handler for a job type."""

    def decorator(func: Handler) -> Handler:
        _HANDLERS[job_type] = func
        return func

    return decorator


def get_handler(job_type: JobType) -> Handler | None:
    return _HANDLERS.get(job_type)


def _touch(job: JobStatus, **updates: object) -> JobStatus:
    return job.model_copy(
        update={**updates, "updated_at": datetime.now(UTC)}
    )


def process_job(job: JobStatus, store: JobStore) -> JobStatus:
    """Run one job to a terminal state, or requeue it for another attempt.

    Every log line carries the correlation id so a support query can be traced
    across Laravel and the AI service without the student repeating anything.
    """
    settings = get_settings()
    log = logger.bind(
        job_uuid=str(job.job_uuid),
        job_type=job.job_type.value,
        correlation_id=job.correlation_id,
        attempt=job.attempts,
    )

    handler = get_handler(job.job_type)
    if handler is None:
        log.error("job.no_handler")
        finished = _touch(
            job,
            state=JobState.FAILED,
            error=JobError(
                code="no_handler_registered",
                detail=f"No handler for {job.job_type.value}",
                retryable=False,
            ),
        )
        store.save(finished)
        _emit_laravel_callback(finished)
        return finished

    try:
        result = handler(job)
    except JobFailure as exc:
        return _handle_failure(job, store, log, exc, settings.job_max_attempts)
    except Exception as exc:  # noqa: BLE001 - worker must never crash on a job
        log.exception("job.unexpected_error")
        failure = JobFailure(
            code="internal_error", detail=type(exc).__name__, retryable=True
        )
        return _handle_failure(job, store, log, failure, settings.job_max_attempts)

    state = JobState.PARTIAL if result.partial else JobState.SUCCEEDED
    finished = _touch(job, state=state, result=result.data, error=None)
    store.save(finished)
    log.info("job.finished", state=state.value)
    _emit_laravel_callback(finished)
    return finished


def _emit_laravel_callback(job: JobStatus) -> None:
    try:
        from app.api.laravel.callbacks import emit_for_laravel_job

        emit_for_laravel_job(job)
    except Exception:  # noqa: BLE001 - never crash the worker on callback issues
        logger.exception(
            "laravel.callback_emit_failed",
            job_uuid=str(job.job_uuid),
        )


def _handle_failure(
    job: JobStatus,
    store: JobStore,
    log: Any,
    failure: JobFailure,
    max_attempts: int,
) -> JobStatus:
    """Requeue a retryable failure, otherwise mark the job failed."""
    error = JobError(
        code=failure.code, detail=failure.detail, retryable=failure.retryable
    )

    if failure.retryable and job.attempts < max_attempts:
        requeued = _touch(job, state=JobState.QUEUED, error=error)
        store.enqueue(requeued)
        log.warning(
            "job.retrying", code=failure.code, attempts_used=job.attempts
        )
        return requeued

    finished = _touch(job, state=JobState.FAILED, error=error)
    store.save(finished)
    log.error("job.failed", code=failure.code)
    _emit_laravel_callback(finished)
    return finished


def run_worker(
    store: JobStore,
    poll_timeout_seconds: int = 5,
    max_jobs: int | None = None,
    idle_sleep_seconds: float = 0.0,
) -> int:
    """Consume jobs until `max_jobs` is reached, or forever if it is None.

    `max_jobs` exists so tests and one-shot runs can bound the loop.
    Returns the number of jobs processed.
    """
    processed = 0
    logger.info("worker.started", max_jobs=max_jobs)

    while max_jobs is None or processed < max_jobs:
        try:
            job = store.claim(timeout_seconds=poll_timeout_seconds)
        except Exception:  # noqa: BLE001 - keep the worker alive
            logger.exception("worker.claim_failed")
            if idle_sleep_seconds:
                time.sleep(idle_sleep_seconds)
            continue
        if job is None:
            if max_jobs is not None:
                break
            if idle_sleep_seconds:
                time.sleep(idle_sleep_seconds)
            continue
        process_job(job, store)
        processed += 1

    logger.info("worker.stopped", processed=processed)
    return processed
