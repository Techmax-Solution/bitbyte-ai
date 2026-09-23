"""FastAPI application entrypoint."""

from fastapi import FastAPI, Response, status
from sqlalchemy import text

from app.api.v1 import (
    assessments,
    course_map,
    flashcards,
    jobs,
    planning,
    retrieval,
    tutor,
)
from app.api.laravel import router as laravel_router
from app.core.config import get_settings
from app.core.database import session_scope

settings = get_settings()

app = FastAPI(
    title="Lumina AI Service",
    version="0.1.0",
    description="Intelligence layer for the Lumina learning platform.",
)

app.include_router(jobs.router, prefix=settings.api_v1_prefix)
app.include_router(retrieval.router, prefix=settings.api_v1_prefix)
app.include_router(course_map.router, prefix=settings.api_v1_prefix)
app.include_router(planning.router, prefix=settings.api_v1_prefix)
app.include_router(tutor.router, prefix=settings.api_v1_prefix)
app.include_router(flashcards.router, prefix=settings.api_v1_prefix)
app.include_router(assessments.router, prefix=settings.api_v1_prefix)
# Laravel RemoteAiProcessor contract (Bearer + /v1/processing-requests).
app.include_router(laravel_router)


@app.get("/health", tags=["ops"])
async def health() -> dict[str, str]:
    """Unauthenticated liveness probe.

    Says only that the process is up. Deliberately checks nothing else: a
    liveness probe that fails when the database is briefly unreachable gets the
    container killed and restarted, which does not fix a database and turns a
    short outage into a crash loop.
    """
    return {"status": "ok", "environment": settings.environment}


@app.get("/ready", tags=["ops"])
async def ready(response: Response) -> dict[str, object]:
    """Unauthenticated readiness probe: can this instance actually do work?

    Separate from liveness because the answers differ. The process can be
    perfectly healthy and still be unable to serve: with no database there is
    nothing to retrieve, and with no embedding deployment nothing can be
    indexed, so every phase downstream correctly reports "not enough evidence".
    That failure surfaces four phases from its cause, which is exactly the kind
    of thing a readiness check exists to catch at deploy time instead.

    Returns 503 when a dependency is missing so an orchestrator holds traffic
    back rather than sending it to an instance that will refuse everything.

    The embedding check reads configuration rather than calling Azure. A probe
    that makes a billable network call every few seconds is its own problem.
    """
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
