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

# Course map failures that will not improve on a retry. A course with
# nothing indexed stays that way until someone uploads something, and
# retrying says nothing new while delaying the message that would.
NON_RETRYABLE_COURSE_MAP_CODES = frozenset(
    {
        "no_usable_sources",
        "insufficient_course_evidence",
        "invalid_model_output",
        "source_verification_failed",
        "dependency_validation_failed",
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


@register_handler(JobType.RETRIEVAL_INDEXING)
def handle_retrieval_indexing(job: JobStatus) -> HandlerResult:
    """Build the retrieval index for an already-processed material.

    Separate from document processing so a chunking or embedding change can be
    replayed without re-reading the original file, which is the whole point of
    keeping source units and retrieval chunks apart.
    """
    from app.core.database import session_scope
    from app.documents.pipeline import process_and_describe
    from app.retrieval.indexing import index_material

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
        units, document, _ = process_and_describe(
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

    with session_scope() as session:
        result = index_material(
            session,
            units,
            document,
            provenance_type=provenance,
            force=bool(job.payload.get("force_reindex")),
        )
        payload = {
            "material_uuid": material_uuid,
            "index_uuid": str(result.index.uuid),
            "index_state": result.state,
            "chunk_count": result.chunk_count,
            "embedded_count": result.embedded_count,
            "reused": result.reused,
            "embedding_model": result.index.embedding_model,
            "chunking_version": result.index.chunking_version,
            "duration_seconds": round(result.duration_seconds, 3),
        }

    from app.retrieval.models import IndexState

    return HandlerResult(
        data=payload,
        # A partly-embedded index is usable via lexical search; saying READY
        # would claim semantic coverage it does not have.
        partial=result.state == IndexState.PARTIAL.value,
    )


@register_handler(JobType.COURSE_MAP_GENERATION)
def handle_course_map_generation(job: JobStatus) -> HandlerResult:
    """Propose a course map from everything currently indexed for a course.

    Reads nothing from disk. Phase 2 already persisted the chunks, so this
    depends only on the database, which is what lets a map be regenerated after
    the uploaded files are long gone.
    """
    from app.core.database import session_scope
    from app.course_intelligence.proposal import generate_proposal, snapshot_hash
    from app.course_intelligence.schemas import ConfirmedMap
    from app.course_intelligence.storage import save_proposal
    from app.evaluation.course_map import measure_proposal

    if job.course_uuid is None:
        raise JobFailure(
            code="invalid_payload",
            detail="course_uuid is required",
            retryable=False,
        )

    raw_map = job.payload.get("confirmed_map")
    try:
        confirmed = ConfirmedMap.model_validate(raw_map) if raw_map else None
    except ValueError as exc:
        raise JobFailure(
            code="invalid_payload",
            detail="confirmed_map did not match the expected shape",
            retryable=False,
        ) from exc

    with session_scope() as session:
        snapshot = snapshot_hash(session, job.course_uuid)
        proposal = generate_proposal(session, job.course_uuid, confirmed)

        if not proposal.topics:
            raise JobFailure(
                code="no_usable_sources",
                detail="No indexed material for this course names any topic",
                retryable=False,
            )

        save_proposal(session, proposal)
        metrics = measure_proposal(proposal)
        data = {
            "course_uuid": str(job.course_uuid),
            "proposal_uuid": str(proposal.uuid),
            "proposal_version": proposal.proposal_version,
            "source_snapshot_hash": snapshot,
            "generator_version": proposal.generator_version,
            "topic_count": proposal.topic_count,
            "module_count": len(proposal.modules),
            "dependency_count": len(proposal.dependencies),
            "coverage_gaps": len(proposal.coverage_gaps),
            "changes": len(proposal.changes),
            "has_scope_anchor": proposal.has_scope_anchor,
            "warnings": proposal.warnings,
            "metrics": metrics.as_dict(),
        }

    # A map whose topics cannot all be studied is still a good map. What makes
    # the result partial is the service knowing it could not assess some of
    # them, or that no syllabus anchored the scope it reported.
    incomplete = not proposal.has_scope_anchor or bool(proposal.coverage_gaps)

    return HandlerResult(data=data, partial=incomplete)


@register_handler(JobType.STUDY_PLAN_GENERATION)
def handle_study_plan_generation(job: JobStatus) -> HandlerResult:
    """Build a student's plan in the background.

    Touches no database. Everything the planner needs arrives in the payload,
    because Laravel owns availability, assessments and missions, and a second
    copy here would only drift from the first.

    Idempotency comes from the snapshot hash rather than from a job identity:
    the same inputs under the same planner and policy produce the same plan, so
    a job delivered twice cannot create two competing active plans.
    """
    from app.planning.plan import build_plan
    from app.planning.schemas import PlanningSnapshot

    raw = job.payload.get("snapshot")
    if not raw:
        raise JobFailure(
            code="invalid_payload",
            detail="payload.snapshot is required",
            retryable=False,
        )

    try:
        snapshot = PlanningSnapshot.model_validate(raw)
    except ValueError as exc:
        raise JobFailure(
            code="invalid_payload",
            detail="snapshot did not match the expected shape",
            retryable=False,
        ) from exc

    plan = build_plan(snapshot)
    mission = plan.today_mission

    data = {
        "plan_uuid": str(plan.uuid),
        "student_uuid": str(plan.student_uuid),
        "input_snapshot_hash": plan.input_snapshot_hash,
        "planner_version": plan.planner_version,
        "policy_version": plan.policy_version,
        "weekly_available_minutes": plan.capacity.weekly_available_minutes,
        "weekly_usable_minutes": plan.capacity.weekly_usable_minutes,
        "capacity_status": plan.capacity.status.value,
        "capacity_shortfall_minutes": plan.capacity.shortfall_minutes,
        "roadmaps": len(plan.roadmaps),
        "mission_uuid": str(mission.uuid) if mission else None,
        "mission_planned_minutes": mission.planned_minutes if mission else 0,
        "mission_activities": len(mission.activities) if mission else 0,
        "courses_represented": len(mission.course_uuids) if mission else 0,
        "warnings": plan.warnings,
    }

    # A plan the student cannot fully act on is still a good plan. What makes
    # the result partial is the service knowing it could not schedule
    # everything that matters, or that it has no availability to plan against.
    incomplete = plan.capacity.has_shortfall or plan.requires_availability

    return HandlerResult(data=data, partial=incomplete)
