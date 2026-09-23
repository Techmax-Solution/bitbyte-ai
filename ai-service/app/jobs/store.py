"""Job persistence.

Two implementations behind one protocol: an in-memory store for tests, and a
Redis-backed store for anything real. The API layer depends on the protocol, so
swapping them is a configuration change rather than a code change.
"""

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
        """Block until a queued job is available, then mark it running.

        Returns None if the timeout expires with nothing queued.
        """
        ...


def _touch(job: JobStatus, **updates: object) -> JobStatus:
    """Return a copy of the job with updates applied and updated_at refreshed."""
    return job.model_copy(
        update={**updates, "updated_at": datetime.now(UTC)}
    )


class InMemoryJobStore:
    """Non-persistent store for tests and local development.

    Not safe across processes: a worker in another process will not see these
    jobs. Use RedisJobStore for anything beyond a single test run.
    """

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
    """Redis-backed store.

    Job records are plain JSON strings keyed by uuid; the pending queue is a
    list consumed with BLPOP so a worker blocks rather than polls.

    Records carry a TTL because a job is a transient work record, not a
    permanent one. Laravel persists anything that must outlive it.
    """

    QUEUE_KEY = "lumina:jobs:queued"
    RECORD_PREFIX = "lumina:jobs:record:"
    RECORD_TTL_SECONDS = 60 * 60 * 24 * 7

    def __init__(self, client: redis.Redis) -> None:
        self._redis = client

    @classmethod
    def from_url(cls, url: str) -> RedisJobStore:
        # socket_timeout must exceed BLPOP timeout or idle waits raise TimeoutError.
        return cls(
            redis.Redis.from_url(
                url,
                decode_responses=True,
                socket_timeout=30,
                socket_connect_timeout=5,
            )
        )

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
            # A record written before a schema change cannot be revived. Drop it
            # rather than crashing the worker on every claim; Laravel will
            # resubmit if the work still matters.
            logger.warning("job.unreadable_record", job_uuid=str(job_uuid))
            self._redis.delete(self._key(job_uuid))
            return None

    def enqueue(self, job: JobStatus) -> None:
        self.save(job)
        self._redis.rpush(self.QUEUE_KEY, str(job.job_uuid))

    def claim(self, timeout_seconds: int = 5) -> JobStatus | None:
        try:
            popped = self._redis.blpop([self.QUEUE_KEY], timeout=timeout_seconds)
        except redis.exceptions.TimeoutError:
            # redis-py may surface idle BLPOP waits as socket TimeoutError.
            return None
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
