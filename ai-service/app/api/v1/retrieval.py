"""Retrieval and grounded answering endpoints.

Internal only: Laravel calls these, the frontend never does. Course scope is a
required field on every request rather than an optional filter, so an unscoped
search cannot be expressed.
"""

from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.deps import require_internal_auth
from app.core.database import session_scope
from app.retrieval.answering import SourceScope, answer_question
from app.retrieval.search import SearchFilters, search

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


class SearchRequest(BaseModel):
    """A course-scoped retrieval request."""

    course_uuid: UUID
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=50)
    material_uuids: list[UUID] | None = None
    material_types: list[str] | None = None
    provenance_types: list[str] | None = None
    min_reliability: str | None = None
    assessment_safe_only: bool = False
    correlation_id: str | None = None


class AnswerRequest(SearchRequest):
    question: str = Field(min_length=1, max_length=2000)
    query: str = ""
    allow_supplementary: bool = False


def _filters(request: SearchRequest) -> SearchFilters:
    return SearchFilters(
        course_uuid=request.course_uuid,
        material_uuids=request.material_uuids,
        material_types=request.material_types,
        provenance_types=request.provenance_types,
        min_reliability=request.min_reliability,
        assessment_safe_only=request.assessment_safe_only,
    )


@router.post("/search", dependencies=[Depends(require_internal_auth)])
async def search_endpoint(request: SearchRequest) -> dict:
    """Course-scoped hybrid retrieval.

    Returns candidates with their citations and reliability, so the caller can
    judge the evidence rather than trusting a rank alone.
    """
    with session_scope() as session:
        results = search(session, request.query, _filters(request), request.top_k)
        return {
            "course_uuid": str(request.course_uuid),
            "result_count": len(results),
            "results": [
                {
                    "chunk_uuid": str(r.chunk_uuid),
                    "material_uuid": str(r.material_uuid),
                    "source_unit_uuids": [str(u) for u in r.source_unit_uuids],
                    "citation": r.citation(),
                    "heading": r.heading_path or r.heading,
                    "text": r.text,
                    "score": round(r.score, 6),
                    "vector_rank": r.vector_rank,
                    "lexical_rank": r.lexical_rank,
                    "reliability": r.reliability,
                    "extraction_method": r.extraction_method,
                    "provenance_type": r.provenance_type,
                    "material_type": r.material_type,
                }
                for r in results
            ],
        }


@router.post("/answer", dependencies=[Depends(require_internal_auth)])
async def answer_endpoint(request: AnswerRequest) -> dict:
    """Grounded answer, or an honest statement that evidence is insufficient.

    Insufficient evidence returns 200 with answerability set, not an error: it
    is a normal product outcome rather than a failure.
    """
    scope = (
        SourceScope.COURSE_PLUS_SUPPLEMENTARY
        if request.allow_supplementary
        else SourceScope.COURSE_MATERIALS_ONLY
    )

    with session_scope() as session:
        results = search(session, request.question, _filters(request), request.top_k)
        grounded = answer_question(
            request.question,
            results,
            scope=scope,
            allow_supplementary=request.allow_supplementary,
            trace_id=request.correlation_id,
        )

        return {
            "answer": grounded.answer,
            "support_status": grounded.support_status.value,
            "answerability": grounded.answerability.value,
            "provenance_class": grounded.provenance_class.value,
            "confidence": grounded.confidence,
            "reason_code": grounded.reason_code,
            "missing_evidence": grounded.missing_evidence,
            "supplementary_note": grounded.supplementary_note,
            "validation_warnings": grounded.validation_warnings,
            "trace_id": grounded.trace_id,
            "citations": [
                {
                    "material_uuid": str(c.material_uuid),
                    "chunk_uuid": str(c.chunk_uuid),
                    "source_unit_uuids": [str(u) for u in c.source_unit_uuids],
                    "locator": c.locator,
                    "heading": c.heading,
                    "provenance_type": c.provenance_type,
                    "reliability": c.reliability,
                    "excerpt": c.excerpt,
                }
                for c in grounded.citations
            ],
            "conflict_citations": [
                {"material_uuid": str(c.material_uuid), "locator": c.locator}
                for c in grounded.conflict_citations
            ],
        }
