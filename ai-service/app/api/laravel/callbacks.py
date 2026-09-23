"""HMAC-signed callbacks Engine → Laravel."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any
from uuid import uuid4

import httpx
import structlog

from app.core.config import get_settings

logger = structlog.get_logger(__name__)


def sign_body(raw_body: str, timestamp: str, secret: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        f"{timestamp}.{raw_body}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def build_callback_envelope(
    *,
    processing_request_uuid: str,
    external_job_id: str,
    event: str,
    status: str,
    contract_version: str = "1.0",
    result: dict[str, Any] | None = None,
    usage: dict[str, Any] | None = None,
    failure_code: str | None = None,
    failure_message: str | None = None,
    processor_version: str = "ai-service-0.1.0",
) -> dict[str, Any]:
    from datetime import UTC, datetime

    return {
        "contract_version": contract_version,
        "event_uuid": str(uuid4()),
        "processing_request_uuid": processing_request_uuid,
        "external_job_id": external_job_id,
        "event": event,
        "status": status,
        "occurred_at": datetime.now(UTC).isoformat(),
        "processor_version": processor_version,
        "result": result,
        "usage": usage or {},
        "failure_code": failure_code,
        "failure_message": failure_message,
    }


def post_callback(callback_url: str, payload: dict[str, Any]) -> bool:
    """POST signed callback. Returns True on 2xx (including already_processed)."""
    settings = get_settings()
    secret = settings.callback_secret or settings.laravel_service_token or settings.internal_api_key
    if not secret:
        logger.error("laravel.callback_secret_missing")
        return False

    raw_body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    timestamp = str(int(time.time()))
    signature = sign_body(raw_body, timestamp, secret)

    try:
        response = httpx.post(
            callback_url,
            content=raw_body.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-AI-Timestamp": timestamp,
                "X-AI-Signature": signature,
            },
            timeout=30.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("laravel.callback_failed", error=str(exc), url=callback_url)
        return False

    if response.status_code >= 200 and response.status_code < 300:
        logger.info(
            "laravel.callback_ok",
            status_code=response.status_code,
            event=payload.get("event"),
            processing_request_uuid=payload.get("processing_request_uuid"),
        )
        return True

    logger.warning(
        "laravel.callback_rejected",
        status_code=response.status_code,
        body=response.text[:300],
    )
    return False


def emit_for_laravel_job(job: Any) -> None:
    """If job carries laravel metadata, emit started/completed/failed callback."""
    payload = job.payload if isinstance(getattr(job, "payload", None), dict) else {}
    meta = payload.get("laravel")
    if not isinstance(meta, dict):
        return

    callback_url = meta.get("callback_url")
    processing_request_uuid = meta.get("processing_request_uuid")
    contract_version = str(meta.get("contract_version") or "1.0")
    if not callback_url or not processing_request_uuid:
        return

    from app.api.laravel.result_adapters import (
        course_map_result_from_job,
        document_result_from_job,
        failure_from_job,
        lesson_content_result_from_job,
        study_roadmap_result_from_job,
    )
    from app.core.enums import JobState

    external_job_id = str(job.job_uuid)
    operation = str(meta.get("requested_operation") or "")

    if job.state in {JobState.SUCCEEDED, JobState.PARTIAL}:
        if operation == "course_map_generation":
            result = course_map_result_from_job(job)
            usage = {
                "provider": "ai-service",
                "model": "course-map-v1",
                "topic_count": len((result or {}).get("topics") or []),
                "module_count": len((result or {}).get("modules") or []),
                "actual_cost": 0.0,
            }
        elif operation in {"study_roadmap_generation", "study_roadmap_replanning"}:
            result = study_roadmap_result_from_job(job)
            usage = {
                "provider": "ai-service",
                "model": "study-roadmap-v1",
                "item_count": len((result or {}).get("items") or []),
                "actual_cost": 0.0,
            }
        elif operation == "lesson_content_generation":
            result = lesson_content_result_from_job(job)
            usage = {
                "provider": "ai-service",
                "model": "lesson-content-v1",
                "block_count": len((result or {}).get("blocks") or []),
                "actual_cost": 0.0,
            }
        else:
            result = document_result_from_job(job)
            usage = {
                "provider": "ai-service",
                "model": "document-extract",
                "chunk_count": len((result or {}).get("chunks") or []),
                "actual_cost": 0.0,
            }
        post_callback(
            callback_url,
            build_callback_envelope(
                processing_request_uuid=str(processing_request_uuid),
                external_job_id=external_job_id,
                event="processing.completed",
                status="completed" if job.state is JobState.SUCCEEDED else "partial",
                contract_version=contract_version,
                result=result,
                usage=usage,
            ),
        )
        return

    if job.state is JobState.FAILED:
        code, message = failure_from_job(job)
        post_callback(
            callback_url,
            build_callback_envelope(
                processing_request_uuid=str(processing_request_uuid),
                external_job_id=external_job_id,
                event="processing.failed",
                status="failed",
                contract_version=contract_version,
                failure_code=code,
                failure_message=message,
            ),
        )
