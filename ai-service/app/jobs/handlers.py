"""Job handlers."""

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

# Permanent properties of the file: retrying only delays the message.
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

# Nothing indexed stays that way until someone uploads something.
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
    """Extract an uploaded material into citable chunks."""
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
    # Returned inline: they are the faithful record, chunks are derived from them.
    payload["source_units"] = [u.model_dump(mode="json") for u in units]

    return HandlerResult(
        data=payload,
        partial=result.state is ProcessingState.PARTIAL,
    )


def _load_material(job: JobStatus) -> bytes:
    """Fetch the file's bytes."""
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
    """Build the retrieval index for an already-processed material."""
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
        # READY would claim semantic coverage a partial index does not have.
        partial=result.state == IndexState.PARTIAL.value,
    )


@register_handler(JobType.COURSE_MAP_GENERATION)
def handle_course_map_generation(job: JobStatus) -> HandlerResult:
    """Propose a course map from everything currently indexed for a course."""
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

    # Partial means the service knows it could not assess some topics.
    incomplete = not proposal.has_scope_anchor or bool(proposal.coverage_gaps)

    return HandlerResult(data=data, partial=incomplete)


@register_handler(JobType.STUDY_PLAN_GENERATION)
def handle_study_plan_generation(job: JobStatus) -> HandlerResult:
    """Build a student's plan in the background."""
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

    # Partial means it could not schedule everything that matters.
    incomplete = plan.capacity.has_shortfall or plan.requires_availability

    return HandlerResult(data=data, partial=incomplete)


# A topic the material cannot teach stays that way until someone uploads.
NON_RETRYABLE_TUTOR_CODES = frozenset(
    {
        "insufficient_lesson_evidence",
        "invalid_payload",
        "no_usable_sources",
    }
)


@register_handler(JobType.LESSON_GENERATION)
def handle_lesson_generation(job: JobStatus) -> HandlerResult:
    """Plan a guided lesson ahead of a student opening it."""
    from app.core.database import session_scope
    from app.tutor.evidence import blocked_outcome, gather_topic_evidence
    from app.tutor.planner import plan_lesson, plan_warnings
    from app.tutor.schemas import SessionStartRequest

    raw = job.payload.get("request")
    if not raw:
        raise JobFailure(
            code="invalid_payload",
            detail="payload.request is required",
            retryable=False,
        )

    try:
        request = SessionStartRequest.model_validate(raw)
    except ValueError as exc:
        raise JobFailure(
            code="invalid_payload",
            detail="request did not match the expected shape",
            retryable=False,
        ) from exc

    with session_scope() as session:
        evidence = gather_topic_evidence(
            session, request.course_uuid, request.topic
        )

    blocked = blocked_outcome(
        evidence, request.topic.title, allow_supplementary=request.allow_supplementary
    )
    if blocked is not None:
        raise JobFailure(
            code="insufficient_lesson_evidence",
            detail=blocked.reason.value,
            retryable=False,
        )

    plan = plan_lesson(request, evidence)
    warnings = plan_warnings(plan, request.activity.estimated_minutes)

    data = {
        "session_uuid": str(request.session_uuid),
        "plan_uuid": str(plan.uuid),
        "course_uuid": str(request.course_uuid),
        "topic_uuid": str(plan.topic_uuid) if plan.topic_uuid else None,
        "session_type": plan.session_type.value,
        "learning_objective": plan.learning_objective,
        "objective_is_ai_inferred": plan.learning_objective_is_ai_inferred,
        "step_count": len(plan.steps),
        "interaction_count": plan.interaction_count,
        "planned_minutes": plan.planned_minutes,
        "budget_minutes": request.activity.estimated_minutes,
        "support_status": plan.support_status,
        "source_scope": plan.source_scope.value,
        "retrieval_trace_id": plan.retrieval_trace_id,
        "pedagogy_version": plan.pedagogy_version,
        "lesson_plan_version": plan.lesson_plan_version,
        "prompt_version": plan.prompt_version,
        "warnings": warnings + list(evidence.warnings),
    }

    # Partial means the lesson will have to carry a caveat.
    incomplete = bool(warnings) or bool(evidence.warnings)

    return HandlerResult(data=data, partial=incomplete)


# A topic the material cannot teach stays that way until someone uploads.
NON_RETRYABLE_FLASHCARD_CODES = frozenset(
    {
        "insufficient_instructional_evidence",
        "missing_source_coverage",
        "blocked_low_confidence",
        "no_testable_concepts",
        "invalid_payload",
    }
)


@register_handler(JobType.FLASHCARD_GENERATION)
def handle_flashcard_generation(job: JobStatus) -> HandlerResult:
    """Build cards for one confirmed topic in the background."""
    from app.core.database import session_scope
    from app.flashcards.generation import generate_from_db
    from app.flashcards.schemas import GenerationStatus, TopicCardRequest

    raw = job.payload.get("request")
    if not raw:
        raise JobFailure(
            code="invalid_payload",
            detail="payload.request is required",
            retryable=False,
        )

    try:
        request = TopicCardRequest.model_validate(raw)
    except ValueError as exc:
        raise JobFailure(
            code="invalid_payload",
            detail="request did not match the expected shape",
            retryable=False,
        ) from exc

    with session_scope() as session:
        result = generate_from_db(session, request)

    if result.status is not GenerationStatus.GENERATED:
        raise JobFailure(
            code=result.status.value,
            detail=result.reason_code or result.status.value,
            retryable=result.status.value not in NON_RETRYABLE_FLASHCARD_CODES,
        )

    data = {
        "course_uuid": str(request.course_uuid),
        "topic_uuid": str(result.topic_uuid) if result.topic_uuid else None,
        "topic_title": result.topic_title,
        "status": result.status.value,
        "card_count": len(result.cards),
        "rejected_count": len(result.rejected),
        "candidates_considered": result.candidates_considered,
        "type_distribution": result.type_distribution,
        "needs_review_count": sum(
            1 for card in result.cards if card.status.value == "needs_review"
        ),
        "support_status": result.support_status,
        "generation_version": result.generation_version,
        "retrieval_trace_id": result.retrieval_trace_id,
        "source_snapshot": result.source_snapshot,
        "cards": [card.model_dump(mode="json") for card in result.cards],
        "warnings": result.warnings,
    }

    # Partial means somebody has to look at the flagged cards.
    incomplete = bool(result.warnings) or any(
        card.status.value == "needs_review" for card in result.cards
    )

    return HandlerResult(data=data, partial=incomplete)


# A topic the material cannot assess stays that way until someone uploads.
NON_RETRYABLE_ASSESSMENT_CODES = frozenset(
    {
        "insufficient_assessment_evidence",
        "missing_source_coverage",
        "blocked_low_confidence",
        "no_valid_questions",
        "invalid_topic",
        "invalid_payload",
    }
)


@register_handler(JobType.QUIZ_GENERATION)
def handle_quiz_generation(job: JobStatus) -> HandlerResult:
    """Build a quiz for confirmed topics in the background."""
    from app.assessments.generation import generate_from_db
    from app.assessments.schemas import GenerationStatus, QuizGenerationRequest
    from app.core.database import session_scope

    raw = job.payload.get("request")
    if not raw:
        raise JobFailure(
            code="invalid_payload",
            detail="payload.request is required",
            retryable=False,
        )

    try:
        request = QuizGenerationRequest.model_validate(raw)
    except ValueError as exc:
        raise JobFailure(
            code="invalid_payload",
            detail="request did not match the expected shape",
            retryable=False,
        ) from exc

    with session_scope() as session:
        result = generate_from_db(session, request)

    if result.status not in {GenerationStatus.GENERATED, GenerationStatus.PARTIAL}:
        raise JobFailure(
            code=result.status.value,
            detail=result.reason_code or result.status.value,
            retryable=result.status.value not in NON_RETRYABLE_ASSESSMENT_CODES,
        )

    quiz = result.quiz
    data = {
        "course_uuid": str(request.course_uuid),
        "assessment_type": request.assessment_type.value,
        "status": result.status.value,
        "quiz_uuid": str(quiz.uuid) if quiz else None,
        "requested_count": result.requested_count,
        "generated_valid_count": result.generated_valid_count,
        "candidates_considered": result.candidates_considered,
        "rejected_count": len(result.rejected),
        "reused_count": result.reused_count,
        "unfulfilled": [u.model_dump(mode="json") for u in result.unfulfilled],
        "rejection_reasons": sorted(
            {reason.value for r in result.rejected for reason in r.reasons}
        ),
        "quiz": quiz.model_dump(mode="json") if quiz else None,
        "warnings": result.warnings,
    }

    # Partial is a fact about the material rather than a failure.
    return HandlerResult(
        data=data, partial=result.status is GenerationStatus.PARTIAL
    )
