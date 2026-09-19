"""FastAPI application entrypoint."""

from fastapi import FastAPI, Response, status
from sqlalchemy import text

from app.api.v1 import (
    assessments,
    course_map,
    flashcards,
    jobs,
    mastery,
    planning,
    retrieval,
    revision,
    tutor,
)
from app.core.config import get_settings
from app.core.database import session_scope

settings = get_settings()

app = FastAPI(
    title="BitByte AI Service",
    version="0.1.0",
    description="Intelligence layer for the BitByte learning platform.",
)

app.include_router(jobs.router, prefix=settings.api_v1_prefix)
app.include_router(retrieval.router, prefix=settings.api_v1_prefix)
app.include_router(course_map.router, prefix=settings.api_v1_prefix)
app.include_router(planning.router, prefix=settings.api_v1_prefix)
app.include_router(tutor.router, prefix=settings.api_v1_prefix)
app.include_router(flashcards.router, prefix=settings.api_v1_prefix)
app.include_router(assessments.router, prefix=settings.api_v1_prefix)
app.include_router(mastery.router, prefix=settings.api_v1_prefix)
app.include_router(revision.router, prefix=settings.api_v1_prefix)


@app.get("/health", tags=["ops"])
async def health() -> dict[str, str]:
    """Unauthenticated liveness probe."""
    return {"status": "ok", "environment": settings.environment}


@app.get("/ready", tags=["ops"])
async def ready(response: Response) -> dict[str, object]:
    """Unauthenticated readiness probe: can this instance actually do work?"""
    checks: dict[str, str] = {}

    try:
        with session_scope() as db:
            db.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:  # noqa: BLE001 - the reason is the payload
        checks["database"] = f"unavailable: {type(exc).__name__}"

    if settings.azure_openai_endpoint and settings.azure_openai_key:
        checks["embeddings"] = "configured"
    else:
        checks["embeddings"] = "not configured: retrieval will return nothing"

    if settings.ocr_enabled and not settings.azure_docint_endpoint:
        # Not fatal: PDFs with a text layer are read locally. Scans are not.
        checks["ocr"] = "enabled but not configured: scanned material will fail"
    else:
        checks["ocr"] = "ok"

    blocking = ("database", "embeddings")
    ready_now = all(
        checks[name] in {"ok", "configured"} for name in blocking
    )
    if not ready_now:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": "ready" if ready_now else "not_ready",
        "environment": settings.environment,
        "checks": checks,
    }
