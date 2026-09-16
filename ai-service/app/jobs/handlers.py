"""Job handlers.

Each phase registers its handlers here. Phase 1 replaces the document
processing stub with real extraction.
"""

import structlog

from app.core.enums import JobType
from app.core.schemas import JobStatus
from app.jobs.worker import HandlerResult, JobFailure, register_handler

logger = structlog.get_logger(__name__)


@register_handler(JobType.DOCUMENT_PROCESSING)
def handle_document_processing(job: JobStatus) -> HandlerResult:
    """Walking-skeleton handler for document processing.

    Proves the queue end to end without doing real extraction. Phase 1 replaces
    the body with the PDF/PPTX/DOCX pipeline; the contract it returns against
    (material_uuid in, chunks plus processing state out) stays the same.
    """
    material_uuid = job.payload.get("material_uuid")
    if not material_uuid:
        raise JobFailure(
            code="missing_material_uuid",
            detail="payload.material_uuid is required",
            retryable=False,
        )

    logger.info(
        "document_processing.stub",
        correlation_id=job.correlation_id,
        material_uuid=material_uuid,
    )

    return HandlerResult(
        data={
            "material_uuid": material_uuid,
            "processing_state": "ready",
            "chunk_count": 0,
            "note": "stub handler - replaced in Phase 1",
        }
    )
