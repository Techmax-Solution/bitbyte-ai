"""Integration tests for RedisJobStore.

Skipped automatically when Redis is unreachable, so the suite stays green
without Docker. Run `docker compose up -d redis` to exercise them.
"""

from datetime import datetime, timezone
from uuid import uuid4

import pytest
import redis

from app.core.config import get_settings
from app.core.enums import JobState, JobType
from app.core.schemas import JobStatus
from app.jobs.store import RedisJobStore


def _redis_available() -> bool:
    try:
        client = redis.Redis.from_url(
            get_settings().redis_url, socket_connect_timeout=1
        )
        client.ping()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _redis_available(), reason="Redis not running (docker compose up -d redis)"
)


@pytest.fixture
def store() -> RedisJobStore:
    """A store on an isolated key prefix, cleaned up after each test."""
    client = redis.Redis.from_url(get_settings().redis_url, decode_responses=True)
    store = RedisJobStore(client)
    suffix = uuid4().hex[:8]
    store.QUEUE_KEY = f"lumina:test:{suffix}:queued"
    store.RECORD_PREFIX = f"lumina:test:{suffix}:record:"
    yield store
    for key in client.scan_iter(f"lumina:test:{suffix}:*"):
        client.delete(key)


def make_job() -> JobStatus:
    now = datetime.now(timezone.utc)
    return JobStatus(
        job_uuid=uuid4(),
        job_type=JobType.DOCUMENT_PROCESSING,
        state=JobState.QUEUED,
        course_uuid=uuid4(),
        correlation_id="corr-redis-1",
        created_at=now,
        updated_at=now,
    )


def test_job_survives_a_round_trip(store: RedisJobStore) -> None:
    """Serialisation must preserve every field Laravel depends on."""
    job = make_job()
    store.save(job)

    loaded = store.get(job.job_uuid)

    assert loaded is not None
    assert loaded.job_uuid == job.job_uuid
    assert loaded.correlation_id == job.correlation_id
    assert loaded.job_type is JobType.DOCUMENT_PROCESSING
    assert loaded.state is JobState.QUEUED


def test_missing_job_returns_none(store: RedisJobStore) -> None:
    assert store.get(uuid4()) is None


def test_claim_marks_running_and_increments_attempts(store: RedisJobStore) -> None:
    job = make_job()
    store.enqueue(job)

    claimed = store.claim(timeout_seconds=1)

    assert claimed is not None
    assert claimed.state is JobState.RUNNING
    assert claimed.attempts == 1
    assert store.get(job.job_uuid).state is JobState.RUNNING


def test_claim_times_out_on_empty_queue(store: RedisJobStore) -> None:
    assert store.claim(timeout_seconds=1) is None


def test_cancelled_job_is_not_claimed(store: RedisJobStore) -> None:
    job = make_job()
    store.enqueue(job)
    store.save(job.model_copy(update={"state": JobState.CANCELLED}))

    assert store.claim(timeout_seconds=1) is None


def test_queue_is_fifo(store: RedisJobStore) -> None:
    first, second = make_job(), make_job()
    store.enqueue(first)
    store.enqueue(second)

    assert store.claim(timeout_seconds=1).job_uuid == first.job_uuid
    assert store.claim(timeout_seconds=1).job_uuid == second.job_uuid


def test_unreadable_record_is_dropped_not_crashed(store: RedisJobStore) -> None:
    """A record from an older schema must not crash the worker.

    Regression test: adding a required field made every queued job unreadable,
    and the worker died on claim instead of skipping the record.
    """
    job_uuid = uuid4()
    store._redis.set(store._key(job_uuid), '{"job_uuid": "not-a-valid-job"}')

    assert store.get(job_uuid) is None
    # The poisoned record is removed so it cannot fail repeatedly.
    assert store._redis.get(store._key(job_uuid)) is None
