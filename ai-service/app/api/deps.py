"""Shared API dependencies."""

from hmac import compare_digest

from fastapi import Header, HTTPException, status

from app.core.config import get_settings


async def require_internal_auth(
    x_internal_key: str | None = Header(default=None),
) -> None:
    """Reject calls that do not present the shared internal key."""
    settings = get_settings()
    presented = x_internal_key or ""
    if not compare_digest(presented, settings.internal_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_internal_key"
        )
