"""Course map persistence.

The service stores **proposals**. Laravel stores the **confirmed** map, and that
division is the same one Phase 2 drew: the service owns its derived artefacts
and never the canonical record.

What the tables buy, given that Laravel owns the answer:

- **Idempotency.** A snapshot hash over the exact material versions that fed a
  run means regenerating over unchanged inputs returns the existing proposal
  rather than a second competing one.
- **Audit.** When a student asks why a topic appeared, the proposal that
  produced it is still there, with its generator version and the evidence it
  cited.
- **Diffing.** A new proposal is compared against what was confirmed, and
  keeping the previous proposal makes it possible to say what the service itself
  changed its mind about.

`Base` is shared with `app.retrieval.models` so both live in one schema and one
`create_all`, rather than two halves of a database that can drift apart.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.dialects.postgresql import UUID as PgUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.retrieval.models import Base


def utc_now() -> datetime:
    return datetime.now(UTC)


class ProposalState(str, Enum):
    """Lifecycle of a stored proposal.

    Distinct from the `ProposalStatus` in the contract: that one describes where
    the student is in reviewing it, this one describes whether the row is the
    current answer for its course.
    """

    GENERATING = "generating"
    READY = "ready"
    SUPERSEDED = "superseded"
    FAILED = "failed"


class CourseMapProposalRow(Base):
    """One generation run for one course."""

    __tablename__ = "course_map_proposals"

    uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    course_uuid: Mapped[UUID] = mapped_column(PgUUID(as_uuid=True), nullable=False)

    state: Mapped[str] = mapped_column(
        String(20), default=ProposalState.GENERATING.value
    )
    proposal_version: Mapped[int] = mapped_column(Integer, default=1)

    # The exact material versions this run saw. Two runs with the same hash and
    # the same generator version must produce the same map, which is what makes
    # regeneration free rather than merely fast.
    source_snapshot_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    generator_version: Mapped[str] = mapped_column(String(20), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(100), default="")

    has_scope_anchor: Mapped[bool] = mapped_column(Boolean, default=False)
    overall_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    topic_count: Mapped[int] = mapped_column(Integer, default=0)
    ai_inferred_count: Mapped[int] = mapped_column(Integer, default=0)

    warnings: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    failure_code: Mapped[str | None] = mapped_column(String(60), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    modules: Mapped[list[ProposedModuleRow]] = relationship(
        back_populates="proposal", cascade="all, delete-orphan"
    )
    topics: Mapped[list[ProposedTopicRow]] = relationship(
        back_populates="proposal", cascade="all, delete-orphan"
    )
    dependencies: Mapped[list[ProposedDependencyRow]] = relationship(
        back_populates="proposal", cascade="all, delete-orphan"
    )

    __table_args__ = (
        # The idempotency lookup, and the "current proposal for this course"
        # lookup, are the only two queries this table serves.
        Index(
            "ix_proposals_snapshot",
            "course_uuid",
            "source_snapshot_hash",
            "generator_version",
            "state",
        ),
        Index("ix_proposals_course_state", "course_uuid", "state"),
    )


class ProposedModuleRow(Base):
    """A grouping of topics, as one run proposed it."""

    __tablename__ = "proposed_modules"

    uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    proposal_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True),
        ForeignKey("course_map_proposals.uuid", ondelete="CASCADE"),
    )

    title: Mapped[str] = mapped_column(Text, nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, default=0)
    is_ai_inferred: Mapped[bool] = mapped_column(Boolean, default=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)

    source_refs: Mapped[list[dict]] = mapped_column(JSONB, default=list)
    review_flags: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)

    proposal: Mapped[CourseMapProposalRow] = relationship(back_populates="modules")


class ProposedTopicRow(Base):
    """A topic, as one run proposed it.

    `origin_key` is the column that makes a student's rename survivable. It is
    written here, returned to Laravel, and expected back on the confirmed topic;
    without that round trip, a rename is only protected by the weaker
    evidence-overlap match.
    """

    __tablename__ = "proposed_topics"

    uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    proposal_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True),
        ForeignKey("course_map_proposals.uuid", ondelete="CASCADE"),
    )
    module_uuid: Mapped[UUID | None] = mapped_column(
        PgUUID(as_uuid=True),
        ForeignKey("proposed_modules.uuid", ondelete="SET NULL"),
        nullable=True,
    )
    parent_topic_uuid: Mapped[UUID | None] = mapped_column(
        PgUUID(as_uuid=True), nullable=True
    )

    title: Mapped[str] = mapped_column(Text, nullable=False)
    origin_key: Mapped[str] = mapped_column(String(300), nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, default=0)

    scope_status: Mapped[str] = mapped_column(String(20), nullable=False)
    coverage_status: Mapped[str] = mapped_column(String(20), nullable=False)
    coverage_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    is_ai_inferred: Mapped[bool] = mapped_column(Boolean, default=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)

    # Stable pointers to where the topic was found. Unlike source unit UUIDs
    # these survive reprocessing, so they can still recognise the topic after a
    # material is read again.
    evidence_fingerprints: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    source_refs: Mapped[list[dict]] = mapped_column(JSONB, default=list)
    coverage_json: Mapped[dict] = mapped_column(JSONB, default=dict)
    learning_objectives: Mapped[list[dict]] = mapped_column(JSONB, default=list)
    important_concepts: Mapped[list[dict]] = mapped_column(JSONB, default=list)
    past_question_refs: Mapped[list[dict]] = mapped_column(JSONB, default=list)

    duplicate_candidate_uuid: Mapped[UUID | None] = mapped_column(
        PgUUID(as_uuid=True), nullable=True
    )
    duplicate_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    review_flags: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)

    proposal: Mapped[CourseMapProposalRow] = relationship(back_populates="topics")

    __table_args__ = (
        Index("ix_topics_proposal", "proposal_uuid", "sequence"),
        Index("ix_topics_origin_key", "proposal_uuid", "origin_key"),
    )


class ProposedDependencyRow(Base):
    """A proposed prerequisite edge."""

    __tablename__ = "proposed_dependencies"

    uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    proposal_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True),
        ForeignKey("course_map_proposals.uuid", ondelete="CASCADE"),
    )

    prerequisite_topic_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), nullable=False
    )
    dependent_topic_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), nullable=False
    )

    evidence_type: Mapped[str] = mapped_column(String(20), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    explanation: Mapped[str] = mapped_column(Text, default="")
    source_refs: Mapped[list[dict]] = mapped_column(JSONB, default=list)

    proposal: Mapped[CourseMapProposalRow] = relationship(
        back_populates="dependencies"
    )

    __table_args__ = (Index("ix_dependencies_proposal", "proposal_uuid"),)
