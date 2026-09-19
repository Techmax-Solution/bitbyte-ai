"""FastAPI application entrypoint."""

from fastapi import FastAPI

from app.api.v1 import (
    assessments,
    course_map,
    flashcards,
    jobs,
    planning,
    retrieval,
    tutor,
)
from app.core.config import get_settings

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


@app.get("/health", tags=["ops"])
async def health() -> dict[str, str]:
    """Unauthenticated liveness probe."""
    return {"status": "ok", "environment": settings.environment}
