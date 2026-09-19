"""Job persistence."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

import redis
import structlog
from pydantic import ValidationError

from app.core.enums import JobState
from app.core.schemas import JobStatus

logger = structlog.get_logger(__name__)


class JobStore(Protocol):
    """Storage for job records."""

    def save(self, job: JobStatus) -> None: ...

    def get(self, job_uuid: UUID) -> JobStatus | None: ...

    def enqueue(self, job: JobStatus) -> None:
        """Persist the job and make it available to a worker."""
        ...

    def claim(self, timeout_seconds: int = 5) -> JobStatus | None:
        """Block until a queued job is available, then mark it running."""
        ...


def _touch(job: JobStatus, **updates: object) -> JobStatus:
    """Return a copy of the job with updates applied and updated_at refreshed."""
    return job.model_copy(
        update={**updates, "updated_at": datetime.now(UTC)}
    )


class InMemoryJobStore:
    """Non-persistent store for tests and local development."""

    def __init__(self) -> None:
        self._jobs: dict[UUID, JobStatus] = {}
        self._queue: list[UUID] = []

    def save(self, job: JobStatus) -> None:
        self._jobs[job.job_uuid] = job

    def get(self, job_uuid: UUID) -> JobStatus | None:
        return self._jobs.get(job_uuid)

    def enqueue(self, job: JobStatus) -> None:
        self.save(job)
        self._queue.append(job.job_uuid)

    def claim(self, timeout_seconds: int = 5) -> JobStatus | None:
        while self._queue:
            job_uuid = self._queue.pop(0)
            job = self._jobs.get(job_uuid)
            # A job cancelled while queued is skipped rather than run.
            if job is None or job.state is not JobState.QUEUED:
                continue
            running = _touch(job, state=JobState.RUNNING, attempts=job.attempts + 1)
            self.save(running)
            return running
        return None


class RedisJobStore:
    """Redis-backed store."""

    QUEUE_KEY = "bitbyte:jobs:queued"
    RECORD_PREFIX = "bitbyte:jobs:record:"
    RECORD_TTL_SECONDS = 60 * 60 * 24 * 7

    def __init__(self, client: redis.Redis) -> None:
        self._redis = client

    @classmethod
    def from_url(cls, url: str) -> RedisJobStore:
        return cls(redis.Redis.from_url(url, decode_responses=True))

    def _key(self, job_uuid: UUID) -> str:
        return f"{self.RECORD_PREFIX}{job_uuid}"

    def save(self, job: JobStatus) -> None:
        self._redis.set(
            self._key(job.job_uuid),
            job.model_dump_json(),
            ex=self.RECORD_TTL_SECONDS,
        )

    def get(self, job_uuid: UUID) -> JobStatus | None:
        raw = self._redis.get(self._key(job_uuid))
        if raw is None:
            return None
        try:
            return JobStatus.model_validate(json.loads(raw))
        except (ValidationError, ValueError):
            # Dropped rather than crashing the worker; Laravel resubmits if it matters.
            logger.warning("job.unreadable_record", job_uuid=str(job_uuid))
            self._redis.delete(self._key(job_uuid))
            return None

    def enqueue(self, job: JobStatus) -> None:
        self.save(job)
        self._redis.rpush(self.QUEUE_KEY, str(job.job_uuid))

    def claim(self, timeout_seconds: int = 5) -> JobStatus | None:
        popped = self._redis.blpop([self.QUEUE_KEY], timeout=timeout_seconds)
        if popped is None:
            return None
        _, job_uuid_raw = popped
        job = self.get(UUID(job_uuid_raw))
        # Cancelled or expired jobs are dropped rather than executed.
        if job is None or job.state is not JobState.QUEUED:
            return None
        running = _touch(job, state=JobState.RUNNING, attempts=job.attempts + 1)
        self.save(running)
        return running
