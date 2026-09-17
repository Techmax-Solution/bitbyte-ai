"""Storing and reloading course map proposals.

The bridge between the Pydantic contract Laravel sees and the rows the service
keeps. Kept apart from `proposal.py` so that generating a map needs no database
and storing one needs no knowledge of how it was generated.

Superseding is done in the same transaction as the insert. Two proposals both
marked current for one course is the state that makes "which map is the student
looking at" unanswerable, and it is cheaper to make that impossible than to
reconcile it later.
"""

from __future__ import annotations

from uuid import UUID

import structlog
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.course_intelligence.models import (
    CourseMapProposalRow,
    ProposalState,
    ProposedDependencyRow,
    ProposedModuleRow,
    ProposedTopicRow,
)
from app.course_intelligence.schemas import CourseMapProposal

logger = structlog.get_logger(__name__)


def _dump(model) -> dict:
    return model.model_dump(mode="json")


def save_proposal(
    session: Session, proposal: CourseMapProposal
) -> CourseMapProposalRow:
    """Write a proposal, retiring whatever it replaces.

    The caller owns the commit, matching `session_scope` elsewhere in the
    service.
    """
    session.execute(
        update(CourseMapProposalRow)
        .where(
            CourseMapProposalRow.course_uuid == proposal.course_uuid,
            CourseMapProposalRow.state == ProposalState.READY.value,
        )
        .values(state=ProposalState.SUPERSEDED.value)
    )

    previous = session.scalar(
        select(CourseMapProposalRow.proposal_version)
        .where(CourseMapProposalRow.course_uuid == proposal.course_uuid)
        .order_by(CourseMapProposalRow.proposal_version.desc())
        .limit(1)
    )
    proposal.proposal_version = (previous or 0) + 1

    row = CourseMapProposalRow(
        uuid=proposal.uuid,
        course_uuid=proposal.course_uuid,
        state=ProposalState.READY.value,
        proposal_version=proposal.proposal_version,
        source_snapshot_hash=proposal.source_snapshot_hash,
        generator_version=proposal.generator_version,
        embedding_model=proposal.embedding_model,
        has_scope_anchor=proposal.has_scope_anchor,
        overall_confidence=proposal.overall_confidence,
        topic_count=proposal.topic_count,
        ai_inferred_count=proposal.ai_inferred_count,
        warnings=list(proposal.warnings),
    )
    session.add(row)

    for module in proposal.modules:
        session.add(
            ProposedModuleRow(
                uuid=module.uuid,
                proposal_uuid=row.uuid,
                title=module.title,
                sequence=module.sequence,
                is_ai_inferred=module.is_ai_inferred,
                confidence=module.confidence,
                source_refs=[_dump(ref) for ref in module.source_refs],
                review_flags=[flag.value for flag in module.review_flags],
            )
        )

    for topic in proposal.topics:
        session.add(
            ProposedTopicRow(
                uuid=topic.uuid,
                proposal_uuid=row.uuid,
                module_uuid=topic.module_uuid,
                parent_topic_uuid=topic.parent_topic_uuid,
                title=topic.title,
                origin_key=topic.origin_key,
                sequence=topic.sequence,
                scope_status=topic.scope_status.value,
                coverage_status=topic.coverage.status.value,
                coverage_confidence=topic.coverage.confidence,
                is_ai_inferred=topic.is_ai_inferred,
                confidence=topic.confidence,
                evidence_fingerprints=list(topic.evidence_fingerprints),
                source_refs=[_dump(ref) for ref in topic.source_refs],
                coverage_json=_dump(topic.coverage),
                learning_objectives=[_dump(o) for o in topic.learning_objectives],
                important_concepts=[_dump(c) for c in topic.important_concepts],
                past_question_refs=[_dump(r) for r in topic.past_question_refs],
                duplicate_candidate_uuid=topic.duplicate_candidate_uuid,
                duplicate_confidence=topic.duplicate_confidence,
                review_flags=[flag.value for flag in topic.review_flags],
            )
        )

    for dependency in proposal.dependencies:
        session.add(
            ProposedDependencyRow(
                uuid=dependency.uuid,
                proposal_uuid=row.uuid,
                prerequisite_topic_uuid=dependency.prerequisite_topic_uuid,
                dependent_topic_uuid=dependency.dependent_topic_uuid,
                evidence_type=dependency.evidence_type.value,
                confidence=dependency.confidence,
                explanation=dependency.explanation,
                source_refs=[_dump(ref) for ref in dependency.source_refs],
            )
        )

    session.flush()
    logger.info(
        "proposal.saved",
        course_uuid=str(proposal.course_uuid),
        proposal_uuid=str(proposal.uuid),
        version=proposal.proposal_version,
        topics=proposal.topic_count,
    )
    return row


def current_proposal(
    session: Session, course_uuid: UUID
) -> CourseMapProposalRow | None:
    """The proposal a course is currently showing, if any."""
    return session.scalars(
        select(CourseMapProposalRow)
        .where(
            CourseMapProposalRow.course_uuid == course_uuid,
            CourseMapProposalRow.state == ProposalState.READY.value,
        )
        .order_by(CourseMapProposalRow.proposal_version.desc())
        .limit(1)
    ).first()
