"""Map Laravel requested_operation payloads onto engine JobStatus inputs."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import HTTPException, status

from app.api.laravel.url_rewrite import rewrite_laravel_url
from app.core.enums import JobType, MaterialType, ProvenanceType


SUPPORTED_ASYNC_OPS = frozenset(
    {
        "document_process",
        "course_map_generation",
        "study_roadmap_generation",
        "study_roadmap_replanning",
        "lesson_content_generation",
    }
)


def material_type_from_laravel(material: dict[str, Any]) -> MaterialType:
    extension = str(material.get("extension") or "").lower().lstrip(".")
    mime = str(material.get("mime_type") or "").lower()
    mapping = {
        "pdf": MaterialType.PDF,
        "pptx": MaterialType.PPTX,
        "ppt": MaterialType.PPTX,
        "docx": MaterialType.DOCX,
        "doc": MaterialType.DOCX,
        "png": MaterialType.IMAGE,
        "jpg": MaterialType.IMAGE,
        "jpeg": MaterialType.IMAGE,
        "webp": MaterialType.IMAGE,
    }
    if extension in mapping:
        return mapping[extension]
    if "pdf" in mime:
        return MaterialType.PDF
    if "presentation" in mime or "powerpoint" in mime:
        return MaterialType.PPTX
    if "word" in mime or "document" in mime:
        return MaterialType.DOCX
    if mime.startswith("image/"):
        return MaterialType.IMAGE
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=f"unsupported_material_type:{extension or mime or 'unknown'}",
    )


def provenance_from_source_type(source_type: str | None) -> ProvenanceType:
    value = (source_type or "").lower()
    if "student" in value:
        return ProvenanceType.STUDENT_SOURCE
    return ProvenanceType.LECTURER_SOURCE


def to_document_job_payload(body: dict[str, Any]) -> dict[str, Any]:
    material = body.get("material") if isinstance(body.get("material"), dict) else {}
    access = body.get("document_access") if isinstance(body.get("document_access"), dict) else {}
    callback = body.get("callback") if isinstance(body.get("callback"), dict) else {}

    material_uuid = material.get("uuid")
    course_uuid = material.get("course_uuid")
    if not course_uuid and isinstance(body.get("course"), dict):
        course_uuid = body["course"].get("uuid")
    document_url = access.get("url")

    if not material_uuid or not document_url:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="material.uuid and document_access.url are required",
        )

    material_type = material_type_from_laravel(material)

    return {
        "job_type": JobType.DOCUMENT_PROCESSING,
        "course_uuid": UUID(str(course_uuid)) if course_uuid else None,
        "correlation_id": str(
            callback.get("correlation_id")
            or body.get("processing_request_uuid")
            or material_uuid
        ),
        "payload": {
            "material_uuid": str(material_uuid),
            "material_type": material_type.value,
            "provenance_type": provenance_from_source_type(
                material.get("source_type") if isinstance(material.get("source_type"), str) else None
            ).value,
            "document_url": rewrite_laravel_url(str(document_url)),
            "original_filename": material.get("original_filename"),
            "mime_type": material.get("mime_type"),
            "extension": material.get("extension"),
            "checksum_sha256": material.get("checksum_sha256"),
            "laravel": {
                "processing_request_uuid": str(body.get("processing_request_uuid")),
                "callback_url": rewrite_laravel_url(callback.get("url")),
                "contract_version": str(body.get("contract_version") or "1.0"),
                "requested_operation": str(body.get("requested_operation") or "document_process"),
                "idempotency_key": str(body.get("idempotency_key") or ""),
            },
        },
    }


def to_course_map_job_payload(body: dict[str, Any]) -> dict[str, Any]:
    course = body.get("course") if isinstance(body.get("course"), dict) else {}
    callback = body.get("callback") if isinstance(body.get("callback"), dict) else {}
    sources_access = (
        body.get("sources_access") if isinstance(body.get("sources_access"), dict) else {}
    )
    source_snapshot = (
        body.get("source_snapshot") if isinstance(body.get("source_snapshot"), dict) else {}
    )

    course_uuid = course.get("uuid")
    sources_url = sources_access.get("url")
    if not course_uuid or not sources_url:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="course.uuid and sources_access.url are required",
        )

    rewritten_sources = rewrite_laravel_url(str(sources_url))

    return {
        "job_type": JobType.COURSE_MAP_GENERATION,
        "course_uuid": UUID(str(course_uuid)),
        "correlation_id": str(
            callback.get("correlation_id")
            or body.get("processing_request_uuid")
            or course_uuid
        ),
        "payload": {
            "course": course,
            "source_snapshot": source_snapshot,
            "previous_map_context": body.get("previous_map_context"),
            "sources_access_url": rewritten_sources,
            "laravel": {
                "processing_request_uuid": str(body.get("processing_request_uuid")),
                "callback_url": rewrite_laravel_url(callback.get("url")),
                "contract_version": str(body.get("contract_version") or "1.0"),
                "requested_operation": "course_map_generation",
                "idempotency_key": str(body.get("idempotency_key") or ""),
                "sources_access_url": rewritten_sources,
            },
        },
    }


def to_study_roadmap_job_payload(body: dict[str, Any]) -> dict[str, Any]:
    course = body.get("course") if isinstance(body.get("course"), dict) else {}
    callback = body.get("callback") if isinstance(body.get("callback"), dict) else {}
    source_snapshot = (
        body.get("source_snapshot") if isinstance(body.get("source_snapshot"), dict) else {}
    )
    course_map = body.get("course_map") if isinstance(body.get("course_map"), dict) else {}
    operation = str(body.get("requested_operation") or "study_roadmap_generation")

    course_uuid = course.get("uuid")
    if not course_uuid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="course.uuid is required",
        )
    topics = source_snapshot.get("topics")
    if not isinstance(topics, list) or not topics:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="source_snapshot.topics is required",
        )

    return {
        "job_type": JobType.STUDY_PLAN_GENERATION,
        "course_uuid": UUID(str(course_uuid)),
        "correlation_id": str(
            callback.get("correlation_id")
            or body.get("processing_request_uuid")
            or course_uuid
        ),
        "payload": {
            "course": course,
            "course_map": course_map,
            "source_snapshot": source_snapshot,
            "requested_operation": operation,
            "laravel": {
                "processing_request_uuid": str(body.get("processing_request_uuid")),
                "callback_url": rewrite_laravel_url(callback.get("url")),
                "contract_version": str(body.get("contract_version") or "1.0"),
                "requested_operation": operation,
                "idempotency_key": str(body.get("idempotency_key") or ""),
            },
        },
    }


def to_lesson_content_job_payload(body: dict[str, Any]) -> dict[str, Any]:
    course = body.get("course") if isinstance(body.get("course"), dict) else {}
    callback = body.get("callback") if isinstance(body.get("callback"), dict) else {}
    topic = body.get("topic") if isinstance(body.get("topic"), dict) else {}
    source_snapshot = (
        body.get("source_snapshot") if isinstance(body.get("source_snapshot"), dict) else {}
    )
    course_map = body.get("course_map") if isinstance(body.get("course_map"), dict) else {}

    course_uuid = course.get("uuid")
    topic_uuid = topic.get("uuid")
    topic_title = topic.get("title")
    if not course_uuid or not topic_uuid or not topic_title:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="course.uuid, topic.uuid, and topic.title are required",
        )

    return {
        "job_type": JobType.LESSON_GENERATION,
        "course_uuid": UUID(str(course_uuid)),
        "correlation_id": str(
            callback.get("correlation_id")
            or body.get("processing_request_uuid")
            or topic_uuid
        ),
        "payload": {
            "course": course,
            "course_map": course_map,
            "topic": topic,
            "teaching_policy": body.get("teaching_policy"),
            "lesson_format_version": body.get("lesson_format_version") or "1.0",
            "source_snapshot": source_snapshot,
            "requested_operation": "lesson_content_generation",
            "laravel": {
                "processing_request_uuid": str(body.get("processing_request_uuid")),
                "callback_url": rewrite_laravel_url(callback.get("url")),
                "contract_version": str(body.get("contract_version") or "1.0"),
                "requested_operation": "lesson_content_generation",
                "idempotency_key": str(body.get("idempotency_key") or ""),
            },
        },
    }
