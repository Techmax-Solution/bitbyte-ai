"""Assembling a course map proposal.

The staged pipeline, in the order that lets cheap deterministic work settle
before anything expensive runs:

    snapshot sources -> parse outline -> harvest candidates -> classify scope
    -> assess coverage -> read objectives and concepts -> tag past questions
    -> propose dependencies -> flag duplicates -> reconcile with the confirmed
    map

Two shapes are worth knowing about.

**Everything is rebuilt from retrieval chunks.** Source units are not persisted:
Phase 1 produces them, Phase 2 chunks them, and only the chunks survive. Chunks
keep the heading, the heading path, the locator and the material type verbatim,
which is everything the structural rules need, so the units are reconstructed
from them rather than re-reading files that may no longer be reachable.

**Judgement is separated from retrieval.** `build_proposal` takes a callable
that answers "how well is this topic covered", so every decision in this module
can be tested without a database. `generate_proposal` is the thin wrapper that
supplies the real one.

The pipeline can create no topic that is not a heading, an outline entry or a
slide title somewhere in the uploaded material. That is what makes the sparse
content cases hold by construction: a slide reading "Addition / 1 + 1 = 2"
yields the topic Addition, and Subtraction is nowhere in the bytes to be found.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import UUID

import structlog
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import MaterialType, ProvenanceType
from app.course_intelligence.candidates import TopicCandidate, harvest_candidates
from app.course_intelligence.dependencies import propose_dependencies
from app.course_intelligence.diff import reconcile
from app.course_intelligence.duplicates import best_partner, find_duplicates
from app.course_intelligence.objectives import extract_concepts, extract_objectives
from app.course_intelligence.outline import parse_outline
from app.course_intelligence.past_questions import tag_past_questions
from app.course_intelligence.schemas import (
    GENERATOR_VERSION,
    ConfirmedMap,
    CourseMapProposal,
    CoverageAssessment,
    CoverageGap,
    CoverageStatus,
    ProposalStatus,
    ProposedDependency,
    ProposedModule,
    ProposedTopic,
    ReviewFlag,
    ScopeStatus,
    SourceReference,
)
from app.course_intelligence.scope import ScopeDecision, build_context, classify_all
from app.course_intelligence.vocabulary import merge_key
from app.documents.source_units import (
    ContentType,
    ExtractionMethod,
    LocatorType,
    SourceUnit,
    measure,
)
from app.providers.generation import get_generation_provider
from app.retrieval.models import ChunkStatus, IndexState, RetrievalChunk, RetrievalIndex

logger = structlog.get_logger(__name__)

CoverageLookup = Callable[[str], CoverageAssessment]

# Coverage states that make a scoped topic a gap the student can act on.
_GAP_STATES = {CoverageStatus.MISSING, CoverageStatus.MENTION_ONLY}

_FLAG_FOR_COVERAGE = {
    CoverageStatus.MISSING: ReviewFlag.MISSING_COVERAGE,
    CoverageStatus.MENTION_ONLY: ReviewFlag.MENTION_ONLY,
    CoverageStatus.CONFLICTING: ReviewFlag.CONFLICTING_SOURCES,
    CoverageStatus.LOW_CONFIDENCE: ReviewFlag.LOW_CONFIDENCE,
}


def unit_from_chunk(chunk: RetrievalChunk) -> SourceUnit:
    """Rebuild a source unit from the chunk derived from it.

    The chunk is lossy about unit boundaries and faithful about everything the
    structural rules use: the text is verbatim, and the heading, locator and
    material type are carried through unchanged.

    The new UUID is not a problem, and is the reason topic identity is anchored
    on `evidence_fingerprint` instead: a fingerprint names a place in a document,
    so it is the same after reprocessing while every unit UUID has changed.
    """
    locator = chunk.locator_values[0] if chunk.locator_values else None
    return SourceUnit(
        material_uuid=chunk.material_uuid,
        course_uuid=chunk.course_uuid,
        material_type=MaterialType(chunk.material_type),
        locator_type=LocatorType(chunk.locator_type),
        locator_value=locator,
        heading=chunk.heading,
        heading_path=chunk.heading_path,
        raw_text=chunk.chunk_text,
        normalized_text=chunk.chunk_text,
        content_type=ContentType(chunk.content_type),
        sequence=chunk.sequence_start,
        extraction_method=ExtractionMethod(chunk.extraction_method),
        extraction_confidence=chunk.extraction_confidence,
        statistics=measure(chunk.chunk_text),
        content_hash=chunk.content_hash,
    )


def load_course_units(
    session: Session, course_uuid: UUID
) -> tuple[list[SourceUnit], set[UUID]]:
    """Every active chunk for a course, as source units, plus the student's own.

    Which materials the student uploaded themselves is read from the provenance
    Laravel already sets at indexing time, rather than asked for again.
    """
    chunks = session.scalars(
        select(RetrievalChunk)
        .where(
            RetrievalChunk.course_uuid == course_uuid,
            RetrievalChunk.status == ChunkStatus.ACTIVE.value,
        )
        .order_by(RetrievalChunk.material_uuid, RetrievalChunk.sequence_start)
    ).all()

    student = {
        chunk.material_uuid
        for chunk in chunks
        if chunk.provenance_type == ProvenanceType.STUDENT_SOURCE.value
    }
    return [unit_from_chunk(chunk) for chunk in chunks], student


def snapshot_hash(session: Session, course_uuid: UUID) -> str:
    """A deterministic fingerprint of the material versions feeding a run.

    Same snapshot and same generator version means the same map, so a rerun over
    unchanged inputs returns the existing proposal rather than a second,
    competing one. Built from the indexes rather than the chunks because the
    index is what records the file hash and the versions that produced it.
    """
    rows = session.execute(
        select(
            RetrievalIndex.material_uuid,
            RetrievalIndex.file_hash,
            RetrievalIndex.extractor_version,
            RetrievalIndex.chunking_version,
            RetrievalIndex.embedding_model,
        ).where(
            RetrievalIndex.course_uuid == course_uuid,
            RetrievalIndex.state == IndexState.READY.value,
        )
    ).all()

    digest = hashlib.sha256()
    for material, file_hash, extractor, chunking, embedding in sorted(
        rows, key=lambda row: str(row[0])
    ):
        digest.update(
            f"{material}|{file_hash}|{extractor}|{chunking}|{embedding}\n".encode()
        )
    return digest.hexdigest()


def _reference(unit: SourceUnit) -> SourceReference:
    excerpt = " ".join(unit.normalized_text.split())
    return SourceReference(
        material_uuid=unit.material_uuid,
        source_unit_uuids=[unit.uuid],
        locator=unit.citation(),
        heading_path=unit.heading_path or unit.heading,
        material_type=unit.material_type.value,
        reliability=unit.reliability().value,
        excerpt=excerpt[:237] + "..." if len(excerpt) > 240 else excerpt,
    )


def _modules(candidates: list[TopicCandidate]) -> list[ProposedModule]:
    """Modules the material labelled for itself.

    Only explicit MODULE/UNIT/WEEK labels become modules. Grouping topics the
    lecturer never grouped is inference, and with no generation provider
    configured it simply does not happen, which is why nothing here is marked
    `is_ai_inferred`.
    """
    ordered: dict[str, ProposedModule] = {}
    for candidate in candidates:
        label = candidate.module_label
        if not label or label in ordered:
            continue
        ordered[label] = ProposedModule(
            title=label,
            sequence=len(ordered),
            is_ai_inferred=False,
            confidence=0.9,
        )
    return list(ordered.values())


def _units_for(
    candidate: TopicCandidate, units_by_uuid: dict[UUID, SourceUnit]
) -> list[SourceUnit]:
    return [
        units_by_uuid[e.source_unit_uuid]
        for e in candidate.evidence
        if e.source_unit_uuid in units_by_uuid
    ]


def _flags(
    coverage: CoverageAssessment, decision: ScopeDecision, has_duplicate: bool
) -> list[ReviewFlag]:
    flags = list(decision.flags)
    coverage_flag = _FLAG_FOR_COVERAGE.get(coverage.status)
    if coverage_flag is not None and coverage_flag not in flags:
        flags.append(coverage_flag)
    if has_duplicate and ReviewFlag.POSSIBLE_DUPLICATE not in flags:
        flags.append(ReviewFlag.POSSIBLE_DUPLICATE)
    return flags


def build_proposal(
    course_uuid: UUID,
    units: list[SourceUnit],
    coverage_for: CoverageLookup,
    confirmed_map: ConfirmedMap | None = None,
    student_materials: set[UUID] | None = None,
    source_snapshot_hash: str = "",
    embedding_model: str = "",
) -> CourseMapProposal:
    """Turn a course's material into a reviewable proposal.

    Pure apart from the coverage callable, so the whole pipeline can be exercised
    without a database.
    """
    outline_items = parse_outline(units)
    candidates, rejections = harvest_candidates(units, outline_items)

    context = build_context(
        outline_items,
        candidates,
        confirmed_map=confirmed_map,
        student_material_uuids=student_materials,
    )
    decisions = classify_all(candidates, context)
    duplicates = find_duplicates(candidates)
    exam_history = tag_past_questions(candidates, units)

    units_by_uuid = {unit.uuid: unit for unit in units}
    modules_by_label = {m.title: m for m in _modules(candidates)}

    topics: list[ProposedTopic] = []
    gaps: list[CoverageGap] = []
    topic_by_key: dict[str, ProposedTopic] = {}

    for sequence, candidate in enumerate(candidates):
        decision = decisions[candidate.key]
        if decision.status is ScopeStatus.NOT_IN_SCOPE:
            # The student removed it. Assessing coverage for something they
            # deleted is wasted retrieval, and emitting it invites it back.
            continue

        coverage = coverage_for(candidate.title)
        topic_units = _units_for(candidate, units_by_uuid)
        partner = best_partner(candidate.key, duplicates)
        history = exam_history.get(candidate.key)
        module = modules_by_label.get(candidate.module_label or "")

        topic = ProposedTopic(
            module_uuid=module.uuid if module else None,
            title=candidate.title,
            origin_key=candidate.key,
            sequence=sequence,
            scope_status=decision.status,
            coverage=coverage,
            is_ai_inferred=False,
            confidence=round((decision.confidence + coverage.confidence) / 2, 2),
            source_refs=[_reference(unit) for unit in topic_units[:5]],
            evidence_fingerprints=sorted(candidate.fingerprints),
            learning_objectives=extract_objectives(topic_units),
            important_concepts=extract_concepts(topic_units),
            past_question_refs=history.references[:5] if history else [],
            duplicate_confidence=partner.confidence if partner else 0.0,
            review_flags=_flags(coverage, decision, partner is not None),
        )
        topics.append(topic)
        topic_by_key[candidate.key] = topic

        if (
            decision.status
            in {ScopeStatus.CONFIRMED_SCOPE, ScopeStatus.PROBABLE_SCOPE}
            and coverage.status in _GAP_STATES
        ):
            gaps.append(
                CoverageGap(
                    topic_uuid=topic.uuid,
                    topic_title=topic.title,
                    scope_status=decision.status,
                    coverage_status=coverage.status,
                    reason=coverage.explanation,
                )
            )

    # Duplicate pointers are set once every topic has an identity.
    for pair in duplicates:
        left = topic_by_key.get(pair.left_key)
        right = topic_by_key.get(pair.right_key)
        if left is None or right is None:
            continue
        left.duplicate_candidate_uuid = right.uuid
        right.duplicate_candidate_uuid = left.uuid

    # Subtopics: a candidate whose immediate parent is itself a proposed topic.
    for candidate in candidates:
        child = topic_by_key.get(candidate.key)
        if child is None or not candidate.parent_path:
            continue
        parent = topic_by_key.get(merge_key(candidate.parent_path[-1]))
        if parent is not None and parent.uuid != child.uuid:
            child.parent_topic_uuid = parent.uuid

    edges, dependency_issues = propose_dependencies(candidates, units)
    dependencies = [
        ProposedDependency(
            prerequisite_topic_uuid=topic_by_key[edge.prerequisite_key].uuid,
            dependent_topic_uuid=topic_by_key[edge.dependent_key].uuid,
            evidence_type=edge.evidence_type,
            confidence=edge.confidence,
            source_refs=edge.source_refs,
            explanation=edge.explanation,
        )
        for edge in edges
        if edge.prerequisite_key in topic_by_key and edge.dependent_key in topic_by_key
    ]

    warnings = list(dependency_issues)
    if rejections:
        warnings.extend(sorted(set(rejections)))
    if not context.has_outline:
        warnings.append(
            "no_course_outline: scope is inferred from teaching material only"
        )
    if not get_generation_provider().is_configured:
        warnings.append(
            "no_generation_provider: inferred modules, objectives and "
            "dependencies are absent rather than guessed"
        )

    confidences = [t.confidence for t in topics]
    proposal = CourseMapProposal(
        course_uuid=course_uuid,
        status=ProposalStatus.NEEDS_REVIEW,
        source_snapshot_hash=source_snapshot_hash,
        generator_version=GENERATOR_VERSION,
        embedding_model=embedding_model,
        generated_at=datetime.now(UTC),
        modules=list(modules_by_label.values()),
        topics=topics,
        dependencies=dependencies,
        coverage_gaps=gaps,
        overall_confidence=(
            round(sum(confidences) / len(confidences), 2) if confidences else 0.0
        ),
        has_scope_anchor=context.has_scope_anchor,
        warnings=warnings,
    )

    if confirmed_map is not None:
        reconcile(proposal, confirmed_map)

    logger.info(
        "proposal.built",
        course_uuid=str(course_uuid),
        topics=len(proposal.topics),
        modules=len(proposal.modules),
        dependencies=len(proposal.dependencies),
        gaps=len(proposal.coverage_gaps),
        duplicates=len(duplicates),
        has_scope_anchor=proposal.has_scope_anchor,
        teachable=proposal.teachable_topic_count,
    )
    return proposal


def generate_proposal(
    session: Session,
    course_uuid: UUID,
    confirmed_map: ConfirmedMap | None = None,
) -> CourseMapProposal:
    """Generate a proposal for a course from what is indexed today."""
    from app.course_intelligence.coverage import assess_topic_coverage

    units, student_materials = load_course_units(session, course_uuid)
    if not units:
        # A real state, not a failure: the course has nothing indexed yet.
        return CourseMapProposal(
            course_uuid=course_uuid,
            status=ProposalStatus.NEEDS_REVIEW,
            source_snapshot_hash=snapshot_hash(session, course_uuid),
            generated_at=datetime.now(UTC),
            warnings=["no_usable_sources: nothing is indexed for this course yet"],
        )

    embedding_model = session.scalar(
        select(RetrievalIndex.embedding_model).where(
            RetrievalIndex.course_uuid == course_uuid,
            RetrievalIndex.state == IndexState.READY.value,
        )
    )

    return build_proposal(
        course_uuid=course_uuid,
        units=units,
        coverage_for=lambda title: assess_topic_coverage(
            session, course_uuid, title
        ),
        confirmed_map=confirmed_map,
        student_materials=student_materials,
        source_snapshot_hash=snapshot_hash(session, course_uuid),
        embedding_model=embedding_model or "",
    )


def find_reusable_proposal(session: Session, course_uuid: UUID, snapshot: str):
    """An existing proposal for identical inputs at the same generator version.

    The same idempotency rule Phase 2 applies to indexes: identical material,
    processed by identical code, needs no second run.
    """
    from app.course_intelligence.models import CourseMapProposalRow, ProposalState

    return session.scalars(
        select(CourseMapProposalRow).where(
            CourseMapProposalRow.course_uuid == course_uuid,
            CourseMapProposalRow.source_snapshot_hash == snapshot,
            CourseMapProposalRow.generator_version == GENERATOR_VERSION,
            CourseMapProposalRow.state == ProposalState.READY.value,
        )
    ).first()
