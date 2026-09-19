"""Job store wiring."""

from functools import lru_cache

from app.core.config import get_settings
from app.jobs.store import InMemoryJobStore, JobStore, RedisJobStore


@lru_cache
def get_job_store() -> JobStore:
    """Return the configured job store."""
    settings = get_settings()
    if not settings.redis_url:
        return InMemoryJobStore()
    return RedisJobStore.from_url(settings.redis_url)
