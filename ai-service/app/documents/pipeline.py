"""Material processing pipeline."""

from __future__ import annotations

import hashlib
from uuid import UUID

import structlog

from app.core.enums import MaterialType, ProcessingState, ProvenanceType
from app.core.schemas import Chunk
from app.documents.source_units import (
    EXTRACTOR_VERSION,
    ContentStatistics,
    ExtractionMethod,
    LocatorType,
    ProcessedDocument,
    SourceUnit,
    classify_content,
    content_hash,
    measure,
    utc_now,
)
from app.extraction.base import ExtractionError, ExtractionResult
from app.extraction.docx import DocxExtractor
from app.extraction.image import ImageExtractor
from app.extraction.pdf import PdfExtractor
from app.extraction.pptx import PptxExtractor

logger = structlog.get_logger(__name__)

_EXTRACTORS = (
    PdfExtractor(),
    PptxExtractor(),
    DocxExtractor(),
    ImageExtractor(),
)


# Claiming a page number for a format without one fabricates a citation.
_LOCATORS = {
    MaterialType.PPTX: LocatorType.SLIDE,
    MaterialType.DOCX: LocatorType.SECTION,
    MaterialType.IMAGE: LocatorType.IMAGE,
}


def file_hash(data: bytes) -> str:
    """Fingerprint of the uploaded file, for duplicate detection."""
    return hashlib.sha256(data).hexdigest()


def detect_format(data: bytes) -> MaterialType | None:
    """The file's real format, read from its bytes rather than its label."""
    if data.startswith(b"%PDF"):
        return MaterialType.PDF

    # PPTX and DOCX are both ZIP containers; the parts inside say which.
    if data.startswith(b"PK\x03\x04"):
        import zipfile
        from io import BytesIO

        try:
            with zipfile.ZipFile(BytesIO(data)) as archive:
                names = archive.namelist()
        except Exception:  # noqa: BLE001 - a damaged archive is not a format
            return None
        if any(name.startswith("ppt/") for name in names):
            return MaterialType.PPTX
        if any(name.startswith("word/") for name in names):
            return MaterialType.DOCX
        return None

    # Anything Pillow recognises is an image.
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(data)):
            return MaterialType.IMAGE
    except Exception:  # noqa: BLE001 - not an image, or Pillow unavailable
        return None


def get_extractor(material_type: MaterialType, data: bytes | None = None):
    """Return the extractor for a material, or None if unsupported."""
    if data:
        detected = detect_format(data)
        if detected is not None:
            material_type = detected

    for extractor in _EXTRACTORS:
        if extractor.supports(material_type):
            return extractor
    return None


def _leaf_heading(heading_path: str | None) -> str | None:
    """The last element of a heading path, which is a unit's own heading."""
    if not heading_path:
        return None
    return heading_path.split(" > ")[-1]


def to_source_units(
    result: ExtractionResult,
    course_uuid: UUID,
    material_uuid: UUID,
    material_type: MaterialType | None = None,
) -> list[SourceUnit]:
    """Convert extracted units into traceable source units."""
    declared = material_type or result.material_type
    # The format determines whether content is addressed by page, slide or section.
    locator_type = _LOCATORS.get(result.material_type, LocatorType.PAGE)
    units: list[SourceUnit] = []

    for sequence, extracted in enumerate(result.units):
        metadata = dict(extracted.metadata)
        from_ocr = bool(metadata.get("from_ocr"))

        units.append(
            SourceUnit(
                material_uuid=material_uuid,
                course_uuid=course_uuid,
                material_type=declared,
                locator_type=locator_type,
                # A section ordinal is not a page, so no locator value is offered.
                locator_value=(
                    None
                    if locator_type is LocatorType.SECTION
                    else extracted.page_or_slide
                ),
                heading=_leaf_heading(extracted.section),
                heading_path=extracted.section,
                raw_text=extracted.raw_text or extracted.text,
                normalized_text=extracted.text,
                content_type=classify_content(
                    extracted.text, has_heading=bool(extracted.section)
                ),
                sequence=sequence,
                extraction_method=(
                    ExtractionMethod.OCR if from_ocr else ExtractionMethod.NATIVE
                ),
                extraction_confidence=extracted.confidence,
                statistics=measure(
                    extracted.text, image_count=int(metadata.get("image_count", 0))
                ),
                content_hash=content_hash(extracted.text),
                warnings=list(metadata.get("warnings", [])),
                metadata=metadata,
            )
        )
    return units


def _aggregate(units: list[SourceUnit]) -> ContentStatistics:
    """Sum per-unit statistics into a document-level view."""
    totals = ContentStatistics()
    for unit in units:
        stats = unit.statistics
        totals = ContentStatistics(
            character_count=totals.character_count + stats.character_count,
            word_count=totals.word_count + stats.word_count,
            heading_count=totals.heading_count + stats.heading_count,
            paragraph_count=totals.paragraph_count + stats.paragraph_count,
            bullet_count=totals.bullet_count + stats.bullet_count,
            table_count=totals.table_count + stats.table_count,
            formula_count=totals.formula_count + stats.formula_count,
            code_count=totals.code_count + stats.code_count,
            image_count=totals.image_count + stats.image_count,
        )
    return totals


def _assemble(
    result: ExtractionResult,
    data: bytes,
    material_type: MaterialType,
    course_uuid: UUID,
    material_uuid: UUID,
    started: object | None = None,
) -> tuple[list[SourceUnit], ProcessedDocument]:
    """Build source units and the document summary from an extraction result."""
    started = started or utc_now()
    units = to_source_units(result, course_uuid, material_uuid, material_type)
    reliable = sum(1 for unit in units if unit.is_reliable)

    document = ProcessedDocument(
        material_uuid=material_uuid,
        course_uuid=course_uuid,
        material_type=material_type,
        file_hash=file_hash(data),
        file_bytes=len(data),
        processing_status=result.state,
        total_source_units=len(units),
        reliable_source_units=reliable,
        uncertain_source_units=len(units) - reliable,
        failed_locators=list(result.unreadable_pages),
        overall_extraction_confidence=round(result.mean_confidence, 3),
        native_extraction_used=any(
            u.extraction_method is ExtractionMethod.NATIVE for u in units
        ),
        ocr_used=any(u.extraction_method is ExtractionMethod.OCR for u in units),
        statistics=_aggregate(units),
        warnings=sorted({w for unit in units for w in unit.warnings}),
        processing_started_at=started,
        processing_completed_at=utc_now(),
    )

    logger.info(
        "material.processed",
        material_uuid=str(material_uuid),
        state=result.state.value,
        source_units=len(units),
        reliable=reliable,
        ocr_used=document.ocr_used,
        extractor_version=EXTRACTOR_VERSION,
        duration_seconds=document.duration_seconds,
    )
    return units, document


def process_material(
    data: bytes,
    material_type: MaterialType,
    course_uuid: UUID,
    material_uuid: UUID,
    provenance_type: ProvenanceType = ProvenanceType.LECTURER_SOURCE,
) -> tuple[list[SourceUnit], ProcessedDocument]:
    """Extract a file into source units and a document-level summary."""
    units, document, _ = process_and_describe(
        data, material_type, course_uuid, material_uuid, provenance_type
    )
    return units, document


def process_and_describe(
    data: bytes,
    material_type: MaterialType,
    course_uuid: UUID,
    material_uuid: UUID,
    provenance_type: ProvenanceType = ProvenanceType.LECTURER_SOURCE,
) -> tuple[list[SourceUnit], ProcessedDocument, ExtractionResult]:
    """Process a material and also return the raw extraction result."""
    extractor = get_extractor(material_type, data)
    if extractor is None:
        raise ExtractionError(
            code="unsupported_file_type",
            detail=f"No extractor for {material_type.value}",
        )
    result = extractor.extract(data)
    units, document = _assemble(
        result, data, material_type, course_uuid, material_uuid
    )
    return units, document, result


def to_chunks(
    units: list[SourceUnit],
    provenance_type: ProvenanceType = ProvenanceType.LECTURER_SOURCE,
) -> list[Chunk]:
    """Derive citable retrieval chunks from source units."""
    from uuid import uuid4

    from app.core.schemas import SourceRef
    from app.documents.source_units import LocatorType as _LocatorType
    from app.retrieval.chunking import chunk_source_units

    chunks: list[Chunk] = []
    for draft in chunk_source_units(units, provenance_type):
        chunks.append(
            Chunk(
                chunk_uuid=uuid4(),
                course_uuid=draft.course_uuid,
                source=SourceRef(
                    material_uuid=draft.material_uuid,
                    material_type=_material_type_of(units, draft.material_uuid),
                    # No page to turn to, so the citation resolves by heading path.
                    page_or_slide=(
                        None
                        if draft.locator_type is _LocatorType.SECTION
                        or not draft.locator_values
                        else draft.locator_values[0]
                    ),
                    section=draft.heading_path,
                    provenance_type=provenance_type,
                ),
                text=draft.text,
                content_hash=draft.content_hash,
                extraction_confidence=draft.confidence,
                metadata={
                    **draft.metadata,
                    "source_unit_uuid": str(draft.source_unit_uuids[0])
                    if draft.source_unit_uuids
                    else "",
                    "source_unit_uuids": [str(u) for u in draft.source_unit_uuids],
                    "locator_values": list(draft.locator_values),
                },
            )
        )
    return chunks


def _material_type_of(units: list[SourceUnit], material_uuid: UUID) -> MaterialType:
    """The material type of the units a chunk came from."""
    for unit in units:
        if unit.material_uuid == material_uuid:
            return unit.material_type
    return MaterialType.PDF


def summarise(document: ProcessedDocument, result: ExtractionResult) -> dict:
    """Build the job result Laravel stores and renders."""
    return {
        "processing_status": document.processing_status.value,
        "extractor_version": document.extractor_version,
        "file_hash": document.file_hash,
        "total_source_units": document.total_source_units,
        "reliable_source_units": document.reliable_source_units,
        "uncertain_source_units": document.uncertain_source_units,
        "overall_extraction_confidence": document.overall_extraction_confidence,
        "native_extraction_used": document.native_extraction_used,
        "ocr_used": document.ocr_used,
        "failed_locators": document.failed_locators,
        "gap_descriptions": result.describe_gaps(),
        "warnings": document.warnings,
        # Adequacy is a Course Intelligence decision, not an extraction one.
        "statistics": document.statistics.model_dump(),
        "text_density": document.statistics.text_density,
        "duration_seconds": document.duration_seconds,
    }


def is_ready(state: ProcessingState) -> bool:
    """Whether a document is usable by later phases."""
    return state in {ProcessingState.READY, ProcessingState.PARTIAL}
