"""Download Laravel signed material URLs."""

from __future__ import annotations

import httpx
import structlog

from app.core.config import get_settings

logger = structlog.get_logger(__name__)


def fetch_bytes(url: str, *, timeout: float = 120.0) -> bytes:
    settings = get_settings()
    headers: dict[str, str] = {}
    token = settings.laravel_service_token or settings.internal_api_key
    # Signed URLs usually need no auth; Bearer is harmless if present.
    if token:
        headers["Authorization"] = f"Bearer {token}"

    response = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
    if response.status_code >= 400:
        logger.warning(
            "laravel.download_failed",
            status_code=response.status_code,
            url=url[:120],
        )
        response.raise_for_status()
    return response.content
