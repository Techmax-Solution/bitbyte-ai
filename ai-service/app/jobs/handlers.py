"""Job handlers.

Each phase registers its handlers here.
"""

from uuid import UUID

import structlog

from app.core.enums import (
    JobType,
    MaterialType,
    ProcessingState,
    ProvenanceType,
)
from app.core.schemas import JobStatus
from app.documents.pipeline import process_and_describe, summarise
from app.extraction.base import ExtractionError
from app.jobs.worker import HandlerResult, JobFailure, register_handler

logger = structlog.get_logger(__name__)

# Extraction problems are permanent properties of the file. Retrying a
# password-protected PDF three times produces the same answer three times and
# just delays telling the student what is wrong.
NON_RETRYABLE_EXTRACTION_CODES = frozenset(
    {
        "empty_file",
        "empty_pdf",
        "corrupt_pdf",
        "unreadable_pdf",
        "empty_pptx",
        "corrupt_pptx",
        "unreadable_pptx",
        "corrupt_docx",
        "unreadable_docx",
        "password_protected_pdf",
        "no_readable_text",
        "blank_document",
        "text_saved_as_shapes",
        "unsupported_material_type",
        "file_too_large",
        "document_too_long",
    }
)


def _required(job: JobStatus, key: str) -> str:
    value = job.payload.get(key)
    if not value:
        raise JobFailure(
            code="invalid_payload",
            detail=f"payload.{key} is required",
            retryable=False,
        )
    return str(value)


@register_handler(JobType.DOCUMENT_PROCESSING)
def handle_document_processing(job: JobStatus) -> HandlerResult:
    """Extract an uploaded material into citable chunks.

    Returns a PARTIAL result when some pages could not be read, so Laravel can
    show the student exactly which pages are missing rather than implying the
    document was fully understood.
    """
    material_uuid = _required(job, "material_uuid")
    raw_type = _required(job, "material_type")

    try:
        material_type = MaterialType(raw_type)
    except ValueError:
        raise JobFailure(
            code="unsupported_material_type",
            detail=f"Unknown material_type: {raw_type}",
            retryable=False,
        ) from None

    data = _load_material(job)

    provenance = ProvenanceType(
        job.payload.get("provenance_type", ProvenanceType.LECTURER_SOURCE.value)
    )

    try:
        units, document, result = process_and_describe(
            data=data,
            material_type=material_type,
            course_uuid=job.course_uuid,
            material_uuid=UUID(material_uuid),
            provenance_type=provenance,
        )
    except ExtractionError as exc:
        raise JobFailure(
            code=exc.code,
            detail=exc.detail,
            retryable=exc.code not in NON_RETRYABLE_EXTRACTION_CODES,
        ) from exc

    payload = summarise(document, result)
    payload["material_uuid"] = material_uuid
    payload["processed_document_uuid"] = str(document.uuid)
    # Source units are returned inline while there is no store to write them to.
    # They are the faithful record of the document; retrieval chunks are derived
    # from them in Phase 2 rather than replacing them.
    payload["source_units"] = [u.model_dump(mode="json") for u in units]

    return HandlerResult(
        data=payload,
        partial=result.state is ProcessingState.PARTIAL,
    )


def _load_material(job: JobStatus) -> bytes:
    """Fetch the file's bytes.

    How files arrive from Laravel is still an open question in the integration
    contract (presigned URL versus a bytes endpoint). Until that is settled,
    only a local path is supported, which is enough for fixtures and for the
    backend container mounting a shared volume.
    """
    path = job.payload.get("file_path")
    if not path:
        raise JobFailure(
            code="invalid_payload",
            detail="payload.file_path is required until file transfer is agreed",
            retryable=False,
        )

    from pathlib import Path

    file = Path(str(path))
    if not file.is_file():
        raise JobFailure(
            code="material_not_found",
            detail="File path does not exist",
            retryable=True,
        )
    return file.read_bytes()
