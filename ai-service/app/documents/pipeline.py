"""Material processing pipeline.

Turns an uploaded file into chunks that each carry a resolvable citation, and
reports honestly on what could not be read.

Chunking here is one chunk per page. Phase 2 replaces that with retrieval-sized
chunking, but the rule it must preserve is already set: a chunk never spans a
page boundary, because a citation that names two pages cannot be verified by the
student in one click.
"""

from __future__ import annotations

import hashlib
from uuid import UUID, uuid4

import structlog

from app.core.enums import MaterialType, ProvenanceType
from app.core.schemas import Chunk, SourceRef
from app.extraction.base import ExtractionResult
from app.extraction.docx import DocxExtractor
from app.extraction.pdf import PdfExtractor
from app.extraction.pptx import PptxExtractor

logger = structlog.get_logger(__name__)

_EXTRACTORS = (PdfExtractor(), PptxExtractor(), DocxExtractor())


def content_hash(text: str) -> str:
    """Stable fingerprint of a chunk's text.

    Used to detect duplicate uploads and to tell whether a re-extraction
    actually changed anything.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_extractor(material_type: MaterialType):
    """Return the extractor for a material type, or None if unsupported."""
    for extractor in _EXTRACTORS:
        if extractor.supports(material_type):
            return extractor
    return None


def to_chunks(
    result: ExtractionResult,
    course_uuid: UUID,
    material_uuid: UUID,
    provenance_type: ProvenanceType,
) -> list[Chunk]:
    """Convert extracted units into chunks with citations attached.

    `provenance_type` comes from Laravel, which knows whether the student
    uploaded their lecturer's material or their own notes. The AI service cannot
    infer that from the file itself and must not guess.
    """
    return [
        Chunk(
            chunk_uuid=uuid4(),
            course_uuid=course_uuid,
            source=SourceRef(
                material_uuid=material_uuid,
                material_type=result.material_type,
                page_or_slide=unit.page_or_slide,
                section=unit.section,
                provenance_type=provenance_type,
            ),
            text=unit.text,
            content_hash=content_hash(unit.text),
            extraction_confidence=unit.confidence,
            metadata=dict(unit.metadata),
        )
        for unit in result.units
    ]


def process_material(
    data: bytes,
    material_type: MaterialType,
    course_uuid: UUID,
    material_uuid: UUID,
    provenance_type: ProvenanceType = ProvenanceType.LECTURER_SOURCE,
) -> tuple[list[Chunk], ExtractionResult]:
    """Extract a file and produce citable chunks.

    Raises ExtractionError when the file cannot be read at all. Partial results
    return normally: the readable pages are still worth having, and the gaps are
    carried on the result.
    """
    extractor = get_extractor(material_type)
    if extractor is None:
        from app.extraction.base import ExtractionError

        raise ExtractionError(
            code="unsupported_material_type",
            detail=f"No extractor for {material_type.value}",
        )

    result = extractor.extract(data)
    chunks = to_chunks(result, course_uuid, material_uuid, provenance_type)

    assessment_safe = sum(1 for c in chunks if c.is_assessment_safe())
    logger.info(
        "material.processed",
        material_uuid=str(material_uuid),
        state=result.state.value,
        chunks=len(chunks),
        assessment_safe=assessment_safe,
        unreadable_pages=len(result.unreadable_pages),
    )
    return chunks, result


def summarise(result: ExtractionResult, chunks: list[Chunk]) -> dict:
    """Build the job result Laravel stores and renders.

    Deliberately reports `unreadable_pages` explicitly: the UI must be able to
    tell the student which pages are missing, not just that something went wrong.
    """
    return {
        "processing_state": result.state.value,
        "total_pages": result.total_pages,
        "readable_pages": len(result.units),
        "unreadable_pages": result.unreadable_pages,
        "chunk_count": len(chunks),
        "assessment_safe_chunks": sum(1 for c in chunks if c.is_assessment_safe()),
        "mean_extraction_confidence": round(result.mean_confidence, 3),
        "is_large_document": result.is_large,
        # Named gaps where a number is meaningless, e.g. a Word heading.
        "unreadable_labels": result.unreadable_labels,
        # One line per gap saying which part failed and why, so the student
        # can act on it rather than being told only that something failed.
        "gap_descriptions": result.describe_gaps(),
        # Units that read successfully but carry images text extraction
        # cannot see. Not a failure, but coverage of them is incomplete.
        "units_with_unread_visuals": sum(
            1 for u in result.units if u.metadata.get("has_unread_visuals")
        ),
    }
