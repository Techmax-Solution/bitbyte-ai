"""Adapt engine job results into Laravel callback.result shapes."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4


def document_result_from_job(job: Any) -> dict[str, Any]:
    data = job.result if isinstance(getattr(job, "result", None), dict) else {}
    units = data.get("source_units") if isinstance(data.get("source_units"), list) else []

    chunks: list[dict[str, Any]] = []
    for index, unit in enumerate(units):
        if not isinstance(unit, dict):
            continue
        text = (
            str(unit.get("normalized_text") or unit.get("raw_text") or "")
        ).strip()
        if not text:
            continue
        locator = unit.get("locator_value")
        chunk_id = str(unit.get("uuid") or uuid4())
        chunks.append(
            {
                "chunk_id": chunk_id,
                "sequence": int(unit.get("sequence") if unit.get("sequence") is not None else index),
                "text": text,
                "section_title": unit.get("heading"),
                "page_number": locator if isinstance(locator, int) else None,
                "slide_number": locator
                if isinstance(locator, int) and str(unit.get("locator_type") or "") == "slide"
                else None,
                "source_location": {"page": locator} if locator is not None else {},
                "token_estimate": int((unit.get("statistics") or {}).get("token_count") or max(1, len(text) // 4)),
                "metadata": {
                    "extraction_confidence": unit.get("extraction_confidence"),
                    "content_hash": unit.get("content_hash"),
                },
            }
        )

    partial = bool(getattr(getattr(job, "state", None), "value", "") == "partial")
    result_status = "partial" if partial or not chunks else "valid"

    return {
        "result_status": result_status,
        "transfer_strategy": "inline",
        "result_ref": None,
        "processor": "ai-service",
        "processor_version": "ai-service-0.1.0",
        "extraction_method": data.get("extraction_method") or "native",
        "detected_document_type": data.get("detected_document_type"),
        "detected_language": data.get("detected_language") or "en",
        "page_count": data.get("page_count") or data.get("total_pages"),
        "slide_count": data.get("slide_count"),
        "word_count": data.get("word_count"),
        "character_count": data.get("character_count"),
        "ocr_required": bool(data.get("ocr_used") or data.get("ocr_required")),
        "extraction_confidence": data.get("overall_extraction_confidence")
        or data.get("extraction_confidence"),
        "warnings": list(data.get("warnings") or []),
        "processed_at": datetime.now(UTC).isoformat(),
        "chunks": chunks,
    }


def course_map_result_from_job(job: Any) -> dict[str, Any]:
    """Laravel course map completion result — already shaped by generate_laravel_course_map."""
    data = job.result if isinstance(getattr(job, "result", None), dict) else {}
    if "map" in data and "modules" in data and "topics" in data:
        return {
            "map": data.get("map") or {},
            "modules": list(data.get("modules") or []),
            "topics": list(data.get("topics") or []),
        }
    # Native engine shape — best-effort empty shell so Laravel fails validation
    # loudly rather than storing a half-map.
    return {
        "map": {
            "title": "Course map",
            "summary": "Engine returned a non-Laravel proposal shape.",
            "warnings": ["native_result_shape"],
        },
        "modules": [],
        "topics": [],
    }


def study_roadmap_result_from_job(job: Any) -> dict[str, Any]:
    data = job.result if isinstance(getattr(job, "result", None), dict) else {}
    items = list(data.get("items") or []) if isinstance(data.get("items"), list) else []
    roadmap = data.get("roadmap") if isinstance(data.get("roadmap"), dict) else {}
    return {
        "roadmap": {
            "summary": roadmap.get("summary") or data.get("summary") or "Study roadmap",
            "item_count": int(roadmap.get("item_count") or len(items)),
        },
        "items": items,
        "is_demo": bool(data.get("is_demo", False)),
    }


def lesson_content_result_from_job(job: Any) -> dict[str, Any]:
    data = job.result if isinstance(getattr(job, "result", None), dict) else {}
    # Accept nested shapes Laravel also tolerates.
    for key in ("learning_content", "lesson_content", "result"):
        nested = data.get(key)
        if isinstance(nested, dict) and isinstance(nested.get("blocks"), list):
            data = nested
            break
    blocks = list(data.get("blocks") or []) if isinstance(data.get("blocks"), list) else []
    return {
        "title": data.get("title") or "Lesson",
        "objective": data.get("objective") or "",
        "estimated_minutes": int(data.get("estimated_minutes") or 10),
        "warnings": list(data.get("warnings") or []),
        "is_demo": bool(data.get("is_demo", False)),
        "blocks": blocks,
    }


def failure_from_job(job: Any) -> tuple[str, str]:
    error = getattr(job, "error", None)
    if error is None:
        return "PROCESSING_FAILED", "AI processing failed."
    code = str(getattr(error, "code", None) or "PROCESSING_FAILED")
    detail = getattr(error, "detail", None)
    message = str(detail) if detail else code.replace("_", " ")
    return code.upper()[:64], message[:500]
