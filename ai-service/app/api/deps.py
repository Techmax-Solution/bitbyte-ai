"""Shared API dependencies."""

from hmac import compare_digest

from fastapi import Header, HTTPException, status

from app.core.config import get_settings


async def require_internal_auth(
    x_internal_key: str | None = Header(default=None),
) -> None:
    """Reject calls that do not present the shared internal key.

    Only Laravel calls this service; the frontend never does. A shared service
    token is sufficient for MVP and keeps the boundary explicit.

    Compared with `compare_digest` rather than `==`. Python's string equality
    returns as soon as two bytes differ, so the time it takes leaks how much of
    a guess was right, and a key can be recovered a character at a time by
    something patient. The constant-time comparison costs nothing and removes
    the question.
    """
    settings = get_settings()
    presented = x_internal_key or ""
    if not compare_digest(presented, settings.internal_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_internal_key"
        )
