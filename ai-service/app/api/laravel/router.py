"""Laravel AI Engine contract: /v1/* routes."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Response, status

from app.api.laravel.callbacks import build_callback_envelope, post_callback
from app.api.laravel.deps import require_laravel_auth
from app.api.laravel.operations import (
    SUPPORTED_ASYNC_OPS,
    to_course_map_job_payload,
    to_document_job_payload,
    to_lesson_content_job_payload,
    to_study_roadmap_job_payload,
)
from app.api.laravel.store import get_laravel_store
from app.core.config import get_settings
from app.core.enums import JobState
from app.core.schemas import JobStatus
from app.jobs.dependencies import get_job_store

router = APIRouter(prefix="/v1", tags=["laravel-transport"])


@router.get("/health")
async def laravel_health() -> dict[str, Any]:
    """Laravel RemoteAiProcessor::health reads `healthy`."""
    settings = get_settings()
    return {
        "healthy": True,
        "status": "ok",
        "environment": settings.environment,
        "service": "ai-service",
    }


@router.post("/processing-requests", status_code=status.HTTP_202_ACCEPTED)
async def create_processing_request(
    body: dict[str, Any],
    response: Response,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    _auth: None = Depends(require_laravel_auth),
) -> dict[str, Any]:
    processing_request_uuid = str(body.get("processing_request_uuid") or "")
    if not processing_request_uuid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="processing_request_uuid is required",
        )

    idempotency_key = str(
        idempotency_key_header or body.get("idempotency_key") or processing_request_uuid
    )
    store = get_laravel_store()
    existing = store.get_by_idempotency(idempotency_key)
    if existing is not None:
        response.status_code = status.HTTP_200_OK
        return existing

    operation = str(body.get("requested_operation") or "")
    if operation not in SUPPORTED_ASYNC_OPS:
        return {
            "processing_request_uuid": processing_request_uuid,
            "external_job_id": None,
            "status": "rejected",
            "message": (
                f"Operation '{operation}' is not wired on the Laravel transport yet. "
                "Supported: document_process, course_map_generation, "
                "study_roadmap_generation, study_roadmap_replanning, "
                "lesson_content_generation."
            ),
            "mock": False,
        }

    if operation == "course_map_generation":
        mapped = to_course_map_job_payload(body)
        accept_message = "Course map generation accepted."
    elif operation in {"study_roadmap_generation", "study_roadmap_replanning"}:
        mapped = to_study_roadmap_job_payload(body)
        accept_message = (
            "Study roadmap replanning accepted."
            if operation == "study_roadmap_replanning"
            else "Study roadmap generation accepted."
        )
    elif operation == "lesson_content_generation":
        mapped = to_lesson_content_job_payload(body)
        accept_message = "Lesson content generation accepted."
    else:
        mapped = to_document_job_payload(body)
        accept_message = "Document processing accepted."

    job_store = get_job_store()
    now = datetime.now(UTC)
    job = JobStatus(
        job_uuid=uuid4(),
        job_type=mapped["job_type"],
        state=JobState.QUEUED,
        course_uuid=mapped["course_uuid"],
        correlation_id=mapped["correlation_id"],
        payload=mapped["payload"],
        created_at=now,
        updated_at=now,
    )
    job_store.enqueue(job)

    accepted = {
        "processing_request_uuid": processing_request_uuid,
        "external_job_id": str(job.job_uuid),
        "status": "accepted",
        "message": accept_message,
        "mock": False,
    }
    store.put(
        idempotency_key=idempotency_key,
        processing_request_uuid=processing_request_uuid,
        record={
            **accepted,
            "job_uuid": str(job.job_uuid),
            "state": job.state.value,
        },
    )

    # Optional early accepted callback (Laravel also accepts submit response alone).
    callback_url = (mapped["payload"].get("laravel") or {}).get("callback_url")
    if callback_url:
        post_callback(
            str(callback_url),
            build_callback_envelope(
                processing_request_uuid=processing_request_uuid,
                external_job_id=str(job.job_uuid),
                event="processing.accepted",
                status="accepted",
                contract_version=str(body.get("contract_version") or "1.0"),
            ),
        )

    return accepted


@router.get("/processing-requests/{processing_request_uuid}")
async def get_processing_request(
    processing_request_uuid: str,
    _auth: None = Depends(require_laravel_auth),
) -> dict[str, Any]:
    record = get_laravel_store().get_by_request(processing_request_uuid)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")

    job_uuid = record.get("job_uuid") or record.get("external_job_id")
    job = None
    if job_uuid:
        try:
            job = get_job_store().get(UUID(str(job_uuid)))
        except Exception:  # noqa: BLE001
            job = None

    state = job.state.value if job is not None else record.get("state", "queued")
    status_map = {
        "queued": "queued",
        "running": "processing",
        "succeeded": "completed",
        "partial": "completed",
        "failed": "failed",
        "cancelled": "cancelled",
    }
    return {
        "processing_request_uuid": processing_request_uuid,
        "external_job_id": record.get("external_job_id"),
        "status": status_map.get(str(state), str(state)),
        "message": None,
    }


@router.post("/processing-requests/{processing_request_uuid}/cancel")
async def cancel_processing_request(
    processing_request_uuid: str,
    _auth: None = Depends(require_laravel_auth),
) -> dict[str, Any]:
    record = get_laravel_store().get_by_request(processing_request_uuid)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")
    job_uuid = record.get("job_uuid") or record.get("external_job_id")
    if job_uuid:
        job = get_job_store().get(UUID(str(job_uuid)))
        if job is not None and not job.is_terminal:
            cancelled = job.model_copy(
                update={"state": JobState.CANCELLED, "updated_at": datetime.now(UTC)}
            )
            get_job_store().save(cancelled)
    return {"cancelled": True}


@router.post("/tutor/respond")
async def tutor_respond(
    body: dict[str, Any],
    _auth: None = Depends(require_laravel_auth),
) -> dict[str, Any]:
    """Sync tutor turn. Uses request-supplied chunks (no Engine DB lookup)."""
    question = str(body.get("student_message") or body.get("message") or "").strip()
    mode = str(body.get("response_mode") or "explain")
    chunks = body.get("chunks") if isinstance(body.get("chunks"), list) else []

    cited: list[dict[str, Any]] = []
    excerpts: list[str] = []
    for chunk in chunks[:6]:
        if not isinstance(chunk, dict):
            continue
        text = str(chunk.get("text") or "").strip()
        uuid = str(chunk.get("uuid") or chunk.get("chunk_uuid") or "")
        if not text or not uuid:
            continue
        cited.append(
            {
                "chunk_uuid": uuid,
                "page_number": chunk.get("page_number"),
                "excerpt": text[:240],
            }
        )
        excerpts.append(text[:500])

    if not excerpts:
        return {
            "answer": (
                "I do not have enough grounded source material in this session "
                "to answer that yet. Continue the lesson or upload materials that cover this topic."
            ),
            "response_type": mode,
            "grounding": {
                "status": "insufficient_source",
                "sources": [],
                "supplementary_used": False,
                "warnings": ["no_chunks_supplied"],
            },
            "supplementary_used": False,
            "warnings": ["insufficient_source"],
            "suggested_follow_ups": [
                "Which part of the lesson should we revisit?",
            ],
            "usage": {
                "provider": "ai-service",
                "model": "tutor-grounded-extract",
                "total_tokens": 0,
                "actual_cost": 0.0,
            },
        }

    joined = "\n\n".join(excerpts)
    answer = (
        f"Based on your course materials:\n\n"
        f"{joined[:1800]}\n\n"
        f"Regarding your question ({mode}): {question}"
    )

    return {
        "answer": answer[:4000],
        "response_type": mode,
        "grounding": {
            "status": "source_supported",
            "sources": cited,
            "supplementary_used": False,
            "warnings": [],
        },
        "supplementary_used": False,
        "warnings": [],
        "suggested_follow_ups": [
            "Can you walk me through that more slowly?",
            "Give me a short example from the notes.",
        ],
        "usage": {
            "provider": "ai-service",
            "model": "tutor-grounded-extract",
            "total_tokens": max(1, len(answer) // 4),
            "actual_cost": 0.0,
        },
    }
