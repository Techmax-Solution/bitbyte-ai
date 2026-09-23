"""Auth for Laravel-facing /v1 transport."""

from hmac import compare_digest

from fastapi import Header, HTTPException, status

from app.core.config import get_settings


async def require_laravel_auth(
    authorization: str | None = Header(default=None),
    x_internal_key: str | None = Header(default=None),
) -> None:
    """Accept either Bearer token (Laravel) or X-Internal-Key (engine native)."""
    settings = get_settings()
    candidates: list[str] = []

    if authorization and authorization.lower().startswith("bearer "):
        candidates.append(authorization[7:].strip())
    if x_internal_key:
        candidates.append(x_internal_key.strip())

    allowed = [
        value
        for value in (
            settings.laravel_service_token,
            settings.internal_api_key,
        )
        if value
    ]

    if not allowed:
        # Local misconfig: refuse rather than open the door.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="auth_not_configured",
        )

    for presented in candidates:
        for expected in allowed:
            if presented and compare_digest(presented, expected):
                return

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="invalid_credentials",
    )
