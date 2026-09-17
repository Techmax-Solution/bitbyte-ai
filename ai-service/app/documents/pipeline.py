"""Material processing pipeline.

Turns an uploaded file into source units: traceable portions of the original
document, each carrying enough provenance for a later citation to resolve.

    Original file -> Source units -> (Phase 2) Retrieval chunks -> Embeddings

Source units are deliberately NOT retrieval chunks. They preserve the document
as it is, so a change of chunking strategy is a re-chunk rather than a
re-extraction. Chunking lives in app.retrieval and reads from this layer.

The rule this module enforces above all others: it records what the document
says, never what a model knows. No step here calls a language model, so a slide
reading "Addition / 1 + 1 = 2" cannot become anything else. Decomposing that
into subtraction or multiplication is inference, belongs to Course Intelligence,
and must be labelled as inference there.
"""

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


# How each material type locates its content. Claiming a page number for a
# format that has none would fabricate a citation, so DOCX locates by section.
_LOCATORS = {
    MaterialType.PPTX: LocatorType.SLIDE,
    MaterialType.DOCX: LocatorType.SECTION,
    MaterialType.IMAGE: LocatorType.IMAGE,
}


def file_hash(data: bytes) -> str:
    """Fingerprint of the uploaded file, for duplicate detection.

    Laravel decides what to do about a duplicate: keep both, replace, cancel.
    This service only reports the fact.
    """
    return hashlib.sha256(data).hexdigest()


def detect_format(data: bytes) -> MaterialType | None:
    """The file's real format, read from its bytes rather than its label.

    Necessary because `MaterialType` conflates *format* with *role*: a course
    outline may arrive as a PDF, a Word document or a slide deck. Selecting an
    extractor from the declared type alone sent every non-PDF syllabus to the
    PDF extractor, which failed with `corrupt_pdf` - an error that tells the
    student nothing about what actually went wrong.

    Returns None when the format is unrecognised, so the caller can fall back to
    what was declared rather than guessing.
    """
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
    """Return the extractor for a material, or None if unsupported.

    When the bytes are available the real format decides, because that is what
    the extractor actually has to parse. The declared type only carries the
    material's role and must not pick the parser.
    """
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
    """Convert extracted units into traceable source units.

    `material_type` is the type the caller declared, and it wins over the one
    the extractor reports. `MaterialType` carries two different things: a
    *format* (pdf, pptx, docx, image) and a *role* (course_outline,
    past_questions). An extractor only knows the format it just parsed, so a
    syllabus uploaded as a PDF would come back labelled `pdf` and lose the role
    entirely - and with it any way to tell a syllabus from a lecture.
    """
    declared = material_type or result.material_type
    # Locators still follow the format, since that is what determines whether
    # content is addressed by page, slide or section.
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
                # A DOCX section ordinal is not a page a reader can turn to, so
                # it is not offered as a locator value.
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
    """Extract a file into source units and a document-level summary.

    Raises ExtractionError when the file cannot be read at all. A partial result
    returns normally: the readable portions are still worth having, and the gaps
    are named on the document.
    """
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
    """Process a material and also return the raw extraction result.

    The extraction result carries the per-gap reasons that summarise() renders,
    which the document-level summary deliberately does not duplicate.
    """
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
    """Derive citable retrieval chunks from source units.

    The seam between the two layers. Splitting lives in app.retrieval.chunking;
    this converts its drafts into the Chunk contract shared with Laravel, so a
    change of chunking strategy never requires re-reading the original file.
    """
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
                    # A DOCX has no page a reader can turn to, so its citation
                    # resolves by heading path instead of a fabricated number.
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
    """Build the job result Laravel stores and renders.

    Reports gaps by name and reason, not just as a count: the student must be
    able to see which part of their material failed and why.
    """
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
        # Objective measurements only. Whether a topic is adequately covered is
        # a Course Intelligence decision, not an extraction one.
        "statistics": document.statistics.model_dump(),
        "text_density": document.statistics.text_density,
        "duration_seconds": document.duration_seconds,
    }


def is_ready(state: ProcessingState) -> bool:
    """Whether a document is usable by later phases."""
    return state in {ProcessingState.READY, ProcessingState.PARTIAL}
