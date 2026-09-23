"""Generate Laravel-shaped course maps from signed sources_access pulls."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID, uuid4

import structlog

from app.api.laravel.downloads import fetch_bytes
from app.core.enums import MaterialType
from app.course_intelligence.outline import (
    is_boilerplate,
    is_plausible_title,
    looks_like_document_metadata,
)
from app.course_intelligence.proposal import build_proposal
from app.course_intelligence.schemas import (
    CoverageAssessment,
    CoverageStatus,
    ReviewFlag,
)
from app.documents.source_units import (
    ContentType,
    ExtractionMethod,
    LocatorType,
    SourceUnit,
    content_hash,
    measure,
)
from app.jobs.worker import JobFailure

logger = structlog.get_logger(__name__)

_COVERAGE_TO_LARAVEL = {
    CoverageStatus.STRONG: ("well_supported", "direct_support", "high"),
    CoverageStatus.ADEQUATE: ("well_supported", "direct_support", "high"),
    CoverageStatus.LIMITED: ("partially_supported", "partial_support", "medium"),
    CoverageStatus.MENTION_ONLY: ("weakly_supported", "partial_support", "low"),
    CoverageStatus.MISSING: ("insufficient_evidence", "inferred_from_sources", "insufficient"),
    CoverageStatus.CONFLICTING: ("partially_supported", "conflicting_support", "low"),
    CoverageStatus.LOW_CONFIDENCE: ("weakly_supported", "partial_support", "low"),
}


def fetch_sources_payload(url: str) -> dict[str, Any]:
    raw = fetch_bytes(url)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JobFailure(
            code="sources_access_invalid",
            detail="sources_access did not return JSON",
            retryable=False,
        ) from exc
    if not isinstance(data, dict):
        raise JobFailure(
            code="sources_access_invalid",
            detail="sources_access JSON must be an object",
            retryable=False,
        )
    return data


def units_from_sources(
    payload: dict[str, Any],
    *,
    course_uuid: UUID,
) -> tuple[list[SourceUnit], set[UUID], dict[UUID, str]]:
    """Build SourceUnits from Laravel map-generation-sources response.

    Preserves Laravel DocumentChunk UUIDs as SourceUnit.uuid so grounding
    callbacks can cite the same chunk_id Laravel already stores.
    """
    materials = payload.get("materials") if isinstance(payload.get("materials"), list) else []
    units: list[SourceUnit] = []
    student_materials: set[UUID] = set()
    unit_to_chunk: dict[UUID, str] = {}

    for entry in materials:
        if not isinstance(entry, dict):
            continue
        material = entry.get("material") if isinstance(entry.get("material"), dict) else {}
        chunks = entry.get("chunks") if isinstance(entry.get("chunks"), list) else []
        try:
            material_uuid = UUID(str(material.get("uuid")))
        except (TypeError, ValueError, AttributeError):
            continue

        source_type = str(material.get("source_type") or "").lower()
        if "student" in source_type:
            student_materials.add(material_uuid)

        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            text = str(chunk.get("text") or "").strip()
            chunk_id = str(chunk.get("id") or chunk.get("uuid") or "").strip()
            if not text or not chunk_id:
                continue
            try:
                chunk_uuid = UUID(chunk_id)
            except ValueError:
                continue

            page = chunk.get("page_number")
            slide = chunk.get("slide_number")
            if isinstance(slide, int):
                locator_type = LocatorType.SLIDE
                locator_value = slide
                material_type = MaterialType.PPTX
            elif isinstance(page, int):
                locator_type = LocatorType.PAGE
                locator_value = page
                material_type = MaterialType.PDF
            else:
                locator_type = LocatorType.SECTION
                locator_value = None
                material_type = MaterialType.DOCX

            heading = chunk.get("section_title")
            heading_str = str(heading) if heading else None
            unit = SourceUnit(
                uuid=chunk_uuid,
                material_uuid=material_uuid,
                course_uuid=course_uuid,
                material_type=material_type,
                locator_type=locator_type,
                locator_value=locator_value,
                heading=heading_str,
                heading_path=heading_str,
                raw_text=text,
                normalized_text=text,
                content_type=ContentType.HEADING if heading_str and len(text) < 120 else ContentType.PARAGRAPH,
                sequence=int(chunk.get("sequence") or 0),
                extraction_method=ExtractionMethod.NATIVE,
                extraction_confidence=0.9,
                statistics=measure(text),
                content_hash=content_hash(text),
            )
            units.append(unit)
            unit_to_chunk[unit.uuid] = chunk_id

    return units, student_materials, unit_to_chunk


def _heuristic_coverage(units: list[SourceUnit]):
    corpus = " ".join(u.normalized_text.lower() for u in units)

    def coverage_for(title: str) -> CoverageAssessment:
        tokens = [t for t in title.lower().split() if len(t) > 2]
        if not tokens:
            return CoverageAssessment(status=CoverageStatus.MENTION_ONLY, confidence=0.4)
        hits = sum(1 for t in tokens if t in corpus)
        ratio = hits / len(tokens)
        if ratio >= 0.8:
            # Prefer ADEQUATE when the topic has substantial supporting text nearby.
            substantial = any(
                title.lower()[:40] in u.normalized_text.lower() and u.statistics.word_count >= 40
                for u in units
            )
            status = CoverageStatus.STRONG if substantial else CoverageStatus.ADEQUATE
            return CoverageAssessment(status=status, confidence=0.85)
        if ratio >= 0.4:
            return CoverageAssessment(status=CoverageStatus.LIMITED, confidence=0.6)
        if hits:
            return CoverageAssessment(status=CoverageStatus.MENTION_ONLY, confidence=0.45)
        return CoverageAssessment(status=CoverageStatus.MISSING, confidence=0.2)

    return coverage_for


def proposal_to_laravel_result(
    proposal: Any,
    *,
    course_name: str,
    unit_to_chunk: dict[UUID, str],
) -> dict[str, Any]:
    module_ext: dict[UUID, str] = {}
    modules: list[dict[str, Any]] = []
    for index, module in enumerate(proposal.modules or [], start=1):
        external_id = f"m{index}"
        module_ext[module.uuid] = external_id
        modules.append(
            {
                "external_id": external_id,
                "title": module.title,
                "summary": None,
                "sequence": index,
            }
        )

    # If the pipeline found no explicit modules, group everything under one.
    if not modules:
        modules = [
            {
                "external_id": "m1",
                "title": course_name or "Course topics",
                "summary": "Topics harvested from uploaded materials.",
                "sequence": 1,
            }
        ]

    topic_ext: dict[UUID, str] = {}
    topics_out: list[dict[str, Any]] = []
    for index, topic in enumerate(proposal.topics or [], start=1):
        external_id = f"t{index}"
        topic_ext[topic.uuid] = external_id

    for index, topic in enumerate(proposal.topics or [], start=1):
        coverage = topic.coverage.status if topic.coverage else CoverageStatus.ADEQUATE
        source_coverage, grounding_type, confidence_level = _COVERAGE_TO_LARAVEL.get(
            coverage,
            ("partially_supported", "partial_support", "medium"),
        )
        conflicting = coverage is CoverageStatus.CONFLICTING or ReviewFlag.CONFLICTING_SOURCES in (
            topic.review_flags or []
        )
        inferred = bool(topic.is_ai_inferred) or coverage in {
            CoverageStatus.MISSING,
            CoverageStatus.MENTION_ONLY,
        }

        sources: list[dict[str, Any]] = []
        for rank, ref in enumerate((topic.source_refs or [])[:8], start=1):
            chunk_id = None
            for unit_uuid in ref.source_unit_uuids or []:
                chunk_id = unit_to_chunk.get(unit_uuid) or str(unit_uuid)
                if chunk_id:
                    break
            if not chunk_id:
                continue
            sources.append(
                {
                    "chunk_id": chunk_id,
                    "role": "primary" if rank == 1 else "supporting",
                    "grounding_type": grounding_type
                    if grounding_type != "inferred_from_sources"
                    else "partial_support",
                    "relevance_score": round(max(0.35, min(0.98, float(topic.confidence or 0.6))), 2),
                    "rank": rank,
                }
            )

        if inferred and not sources:
            grounding_type = "inferred_from_sources"
            source_coverage = "insufficient_evidence"
            confidence_level = "insufficient"

        module_external_id = "m1"
        if topic.module_uuid and topic.module_uuid in module_ext:
            module_external_id = module_ext[topic.module_uuid]

        parent_external_id = None
        if topic.parent_topic_uuid and topic.parent_topic_uuid in topic_ext:
            parent_external_id = topic_ext[topic.parent_topic_uuid]

        prereqs: list[str] = []
        for dep in proposal.dependencies or []:
            if dep.dependent_topic_uuid == topic.uuid:
                pre = topic_ext.get(dep.prerequisite_topic_uuid)
                if pre and pre not in prereqs:
                    prereqs.append(pre)

        reasons = []
        if sources:
            reasons.append(f"{len(sources)} supporting chunk(s) from course materials")
        if topic.review_flags:
            reasons.extend(str(f.value if hasattr(f, "value") else f) for f in topic.review_flags[:3])
        if not reasons:
            reasons = ["Structural candidate from material headings"]

        topics_out.append(
            {
                "external_id": topic_ext[topic.uuid],
                "module_external_id": module_external_id,
                "title": topic.title,
                "summary": (
                    topic.learning_objectives[0].text
                    if topic.learning_objectives
                    else None
                ),
                "sequence": index,
                "parent_external_id": parent_external_id,
                "prerequisite_external_ids": prereqs[:8],
                "inferred": inferred,
                "conflicting_evidence": conflicting,
                "confidence_level": confidence_level,
                "confidence_score": float(topic.confidence or 0.5),
                "confidence_reasons": reasons[:8],
                "source_coverage": source_coverage,
                "grounding_type": grounding_type,
                "warnings": [str(w) for w in (proposal.warnings or [])[:3]] if inferred else [],
                "sources": sources if not inferred or sources else [],
            }
        )

    # Cap to Laravel limits.
    modules = modules[:40]
    topics_out = topics_out[:400]

    title = course_name.strip() if course_name else "Course map"
    return {
        "map": {
            "title": f"{title} map",
            "summary": (
                f"Proposed {len(modules)} module(s) and {len(topics_out)} topic(s) "
                "from uploaded materials."
            ),
            "warnings": list(proposal.warnings or [])[:8],
        },
        "modules": modules,
        "topics": topics_out,
    }


def generate_laravel_course_map(job: Any) -> dict[str, Any]:
    """Run course map generation for a Laravel transport job."""
    payload = job.payload if isinstance(job.payload, dict) else {}
    meta = payload.get("laravel") if isinstance(payload.get("laravel"), dict) else {}
    sources_url = payload.get("sources_access_url") or meta.get("sources_access_url")
    if not sources_url:
        raise JobFailure(
            code="invalid_payload",
            detail="sources_access_url is required for Laravel course maps",
            retryable=False,
        )

    course_uuid = job.course_uuid
    if course_uuid is None:
        raise JobFailure(code="invalid_payload", detail="course_uuid is required", retryable=False)

    sources = fetch_sources_payload(str(sources_url))
    materials = list(sources.get("materials") or [])
    total = int(sources.get("total_materials") or len(materials))
    if total > len(materials):
        logger.warning(
            "laravel.course_map.sources_truncated",
            total_materials=total,
            fetched=len(materials),
        )
    sources["materials"] = materials

    units, student_materials, unit_to_chunk = units_from_sources(sources, course_uuid=course_uuid)
    if not units:
        raise JobFailure(
            code="no_usable_sources",
            detail="No chunks available from sources_access",
            retryable=False,
        )

    fingerprint = str(
        (payload.get("source_snapshot") or {}).get("fingerprint")
        or sources.get("fingerprint")
        or ""
    )
    course_name = str((payload.get("course") or {}).get("name") or "Course")

    proposal = build_proposal(
        course_uuid=course_uuid,
        units=units,
        coverage_for=_heuristic_coverage(units),
        confirmed_map=None,
        student_materials=student_materials,
        source_snapshot_hash=fingerprint,
        embedding_model="",
    )

    if not proposal.topics:
        # Fall back to a single module of heading-derived chunks so Laravel
        # still receives a reviewable proposal rather than a hard failure.
        logger.warning("laravel.course_map.empty_proposal", course_uuid=str(course_uuid))
        return _fallback_map_from_units(units, course_name=course_name, unit_to_chunk=unit_to_chunk)

    result = proposal_to_laravel_result(
        proposal,
        course_name=course_name,
        unit_to_chunk=unit_to_chunk,
    )
    result["proposal_uuid"] = str(getattr(proposal, "uuid", uuid4()))
    result["generator_version"] = getattr(proposal, "generator_version", "1.0.0")
    return result


def _fallback_map_from_units(
    units: list[SourceUnit],
    *,
    course_name: str,
    unit_to_chunk: dict[UUID, str],
) -> dict[str, Any]:
    topics: list[dict[str, Any]] = []
    seen: set[str] = set()
    for unit in units:
        title = (unit.heading or "").strip() or f"Section {unit.sequence or len(topics) + 1}"
        key = title.lower()
        if key in seen or len(title) < 3:
            continue
        if (
            not is_plausible_title(title)
            or is_boilerplate(title)
            or looks_like_document_metadata(title)
        ):
            continue
        seen.add(key)
        chunk_id = unit_to_chunk.get(unit.uuid, str(unit.uuid))
        topics.append(
            {
                "external_id": f"t{len(topics) + 1}",
                "module_external_id": "m1",
                "title": title[:180],
                "summary": unit.normalized_text[:240],
                "sequence": len(topics) + 1,
                "parent_external_id": None,
                "prerequisite_external_ids": [],
                "inferred": False,
                "conflicting_evidence": False,
                "confidence_level": "medium",
                "confidence_score": 0.55,
                "confidence_reasons": ["Derived from material section heading"],
                "source_coverage": "partially_supported",
                "grounding_type": "partial_support",
                "warnings": [],
                "sources": [
                    {
                        "chunk_id": chunk_id,
                        "role": "primary",
                        "grounding_type": "partial_support",
                        "relevance_score": 0.55,
                        "rank": 1,
                    }
                ],
            }
        )
        if len(topics) >= 40:
            break

    if not topics:
        chunk_id = unit_to_chunk.get(units[0].uuid, str(units[0].uuid))
        topics = [
            {
                "external_id": "t1",
                "module_external_id": "m1",
                "title": "Course introduction",
                "summary": units[0].normalized_text[:240],
                "sequence": 1,
                "parent_external_id": None,
                "prerequisite_external_ids": [],
                "inferred": True,
                "conflicting_evidence": False,
                "confidence_level": "low",
                "confidence_score": 0.4,
                "confidence_reasons": ["Fallback topic from first material chunk"],
                "source_coverage": "weakly_supported",
                "grounding_type": "inferred_from_sources",
                "warnings": ["fallback_map"],
                "sources": [
                    {
                        "chunk_id": chunk_id,
                        "role": "primary",
                        "grounding_type": "partial_support",
                        "relevance_score": 0.4,
                        "rank": 1,
                    }
                ],
            }
        ]

    return {
        "map": {
            "title": f"{course_name} map",
            "summary": "Fallback structure derived from material headings.",
            "warnings": ["fallback_map: proposal pipeline produced no topics"],
        },
        "modules": [
            {
                "external_id": "m1",
                "title": course_name or "Course topics",
                "summary": None,
                "sequence": 1,
            }
        ],
        "topics": topics,
    }
