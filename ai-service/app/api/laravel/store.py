"""Idempotency + processing_request_uuid index for Laravel transport."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import redis

from app.core.config import get_settings


class LaravelRequestStore:
    """Maps idempotency keys / processing request UUIDs to accepted responses."""

    IDEM_PREFIX = "lumina:laravel:idem:"
    REQ_PREFIX = "lumina:laravel:req:"
    TTL_SECONDS = 60 * 60 * 24 * 7

    def __init__(self, client: redis.Redis | None) -> None:
        self._redis = client
        self._memory: dict[str, dict[str, Any]] = {}

    def get_by_idempotency(self, key: str) -> dict[str, Any] | None:
        return self._get(self.IDEM_PREFIX + key)

    def get_by_request(self, processing_request_uuid: str) -> dict[str, Any] | None:
        return self._get(self.REQ_PREFIX + processing_request_uuid)

    def put(self, *, idempotency_key: str, processing_request_uuid: str, record: dict[str, Any]) -> None:
        payload = json.dumps(record)
        if self._redis is None:
            self._memory[self.IDEM_PREFIX + idempotency_key] = record
            self._memory[self.REQ_PREFIX + processing_request_uuid] = record
            return
        pipe = self._redis.pipeline()
        pipe.setex(self.IDEM_PREFIX + idempotency_key, self.TTL_SECONDS, payload)
        pipe.setex(self.REQ_PREFIX + processing_request_uuid, self.TTL_SECONDS, payload)
        pipe.execute()

    def _get(self, key: str) -> dict[str, Any] | None:
        if self._redis is None:
            return self._memory.get(key)
        raw = self._redis.get(key)
        if not raw:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else None


_store: LaravelRequestStore | None = None


def get_laravel_store() -> LaravelRequestStore:
    global _store
    if _store is not None:
        return _store
    settings = get_settings()
    client: redis.Redis | None = None
    if settings.redis_url:
        client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    _store = LaravelRequestStore(client)
    return _store
