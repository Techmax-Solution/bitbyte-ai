"""Job store wiring.

Chooses the store implementation once, at import, so the API and the worker
always agree on where jobs live.
"""

from functools import lru_cache

from app.core.config import get_settings
from app.jobs.store import InMemoryJobStore, JobStore, RedisJobStore


@lru_cache
def get_job_store() -> JobStore:
    """Return the configured job store.

    Falls back to the in-memory store only when Redis is not configured, which
    should be true in tests and never in a deployed environment.
    """
    settings = get_settings()
    if not settings.redis_url:
        return InMemoryJobStore()
    return RedisJobStore.from_url(settings.redis_url)
