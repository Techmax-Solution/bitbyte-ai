"""Shared API dependencies."""

from fastapi import Header, HTTPException, status

from app.core.config import get_settings


async def require_internal_auth(
    x_internal_key: str | None = Header(default=None),
) -> None:
    """Reject calls that do not present the shared internal key.

    Only Laravel calls this service; the frontend never does. A shared service
    token is sufficient for MVP and keeps the boundary explicit.
    """
    settings = get_settings()
    if x_internal_key != settings.internal_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_internal_key"
        )
