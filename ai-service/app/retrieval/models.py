"""Retrieval persistence.

Retrieval chunks are a search artefact derived from Phase 1 source units. They
are deliberately a separate table: chunking strategies and embedding models will
change, and re-chunking must never require re-reading the original file.

Two invariants are enforced here rather than left to callers:

- **Course scope is a column, not a convention.** Every query filters on it, so
  a vector that happens to be similar cannot leak across courses.
- **Only one version of a material is active.** Reprocessing supersedes the old
  chunks rather than adding a second set, so a document cannot appear twice as
  independent evidence.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PgUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Bumped when chunking behaviour changes in a way that alters output, so chunks
# from different strategies stay distinguishable and can be regenerated.
CHUNKING_VERSION = "1.0.0"


class Base(DeclarativeBase):
    pass


class IndexState(str, Enum):
    """Lifecycle of a material's retrieval index.

    Mirrors the job states from Phase 0 rather than inventing a parallel
    vocabulary: PARTIAL means some chunks embedded and some did not, which is a
    usable index with known gaps rather than a failure.
    """

    PENDING = "pending"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    READY = "ready"
    PARTIAL = "partial"
    FAILED = "failed"
    STALE = "stale"


class ChunkStatus(str, Enum):
    """Whether a chunk participates in retrieval.

    Superseded chunks are kept rather than deleted so an answer given last week
    can still be explained, but only ACTIVE chunks are ever searched.
    """

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DELETED = "deleted"


def utc_now() -> datetime:
    return datetime.now(UTC)


class RetrievalIndex(Base):
    """One indexing run over one processed material."""

    __tablename__ = "retrieval_indexes"

    uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    course_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), nullable=False
    )
    material_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), nullable=False
    )
    processed_document_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), nullable=False
    )

    state: Mapped[str] = mapped_column(String(20), default=IndexState.PENDING.value)
    chunking_version: Mapped[str] = mapped_column(String(20), default=CHUNKING_VERSION)
    extractor_version: Mapped[str] = mapped_column(String(20), default="")
    embedding_model: Mapped[str] = mapped_column(String(80), default="")
    embedding_dimensions: Mapped[int] = mapped_column(Integer, default=0)

    # Fingerprint of the source file. Together with the version columns it makes
    # reindexing idempotent: the same input at the same versions is a no-op.
    file_hash: Mapped[str] = mapped_column(String(64), default="")

    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    embedded_count: Mapped[int] = mapped_column(Integer, default=0)
    failure_code: Mapped[str | None] = mapped_column(String(60), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    chunks: Mapped[list[RetrievalChunk]] = relationship(
        back_populates="index", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_retrieval_indexes_course", "course_uuid"),
        Index("ix_retrieval_indexes_material", "material_uuid", "state"),
    )


class RetrievalChunk(Base):
    """A searchable piece of course material, traceable to its source units.

    `chunk_text` is source-derived content only. `embedding_text` may prepend
    structural metadata drawn from the document itself (heading, section) to
    improve retrieval, but never model-generated expansion: enriching a sparse
    slide would make the vector claim coverage the document does not have.
    """

    __tablename__ = "retrieval_chunks"

    uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    index_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), ForeignKey("retrieval_indexes.uuid", ondelete="CASCADE")
    )

    course_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), nullable=False
    )
    material_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), nullable=False
    )
    processed_document_uuid: Mapped[UUID] = mapped_column(
        PgUUID(as_uuid=True), nullable=False
    )
    source_unit_uuids: Mapped[list[UUID]] = mapped_column(
        ARRAY(PgUUID(as_uuid=True)), default=list
    )

    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_text: Mapped[str] = mapped_column(Text, nullable=False)

    heading: Mapped[str | None] = mapped_column(String(300), nullable=True)
    heading_path: Mapped[str | None] = mapped_column(String(600), nullable=True)

    # All locators the chunk draws on. A chunk spanning pages 12 and 13 cites
    # both, because citing only one would point at partial evidence.
    locator_type: Mapped[str] = mapped_column(String(20), default="page")
    locator_values: Mapped[list[int]] = mapped_column(ARRAY(Integer), default=list)

    sequence_start: Mapped[int] = mapped_column(Integer, default=0)
    sequence_end: Mapped[int] = mapped_column(Integer, default=0)
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    character_count: Mapped[int] = mapped_column(Integer, default=0)

    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    extraction_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    reliability: Mapped[str] = mapped_column(String(12), default="high")
    extraction_method: Mapped[str] = mapped_column(String(12), default="native")

    material_type: Mapped[str] = mapped_column(String(20), default="pdf")
    provenance_type: Mapped[str] = mapped_column(String(30), default="lecturer_source")

    # Objective content measurements carried through from Phase 1. A chunk can
    # be perfectly extracted and still hold almost nothing, which the evidence
    # resolver needs in order to tell a mention from an explanation.
    word_count: Mapped[int] = mapped_column(Integer, default=0)
    content_type: Mapped[str] = mapped_column(String(20), default="paragraph")

    embedding: Mapped[list[float] | None] = mapped_column(Vector(1536), nullable=True)
    embedding_model: Mapped[str] = mapped_column(String(80), default="")
    embedding_version: Mapped[str] = mapped_column(String(20), default="")

    search_vector: Mapped[str | None] = mapped_column(TSVECTOR, nullable=True)

    status: Mapped[str] = mapped_column(String(12), default=ChunkStatus.ACTIVE.value)
    chunking_version: Mapped[str] = mapped_column(String(20), default=CHUNKING_VERSION)
    metadata_json: Mapped[dict] = mapped_column(JSONB, default=dict)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    index: Mapped[RetrievalIndex] = relationship(back_populates="chunks")

    __table_args__ = (
        # Course scope leads every retrieval index: it is the filter that must
        # never be optional.
        Index("ix_chunks_course_active", "course_uuid", "status"),
        Index("ix_chunks_material", "material_uuid", "status"),
        Index("ix_chunks_hash", "content_hash"),
        Index(
            "ix_chunks_search",
            "search_vector",
            postgresql_using="gin",
        ),
    )


def create_schema(engine) -> None:
    """Create the extension, tables and vector index.

    Uses IF NOT EXISTS throughout so it is safe to call on every start, which
    keeps local development and tests from needing a separate migration step.
    """
    # Imported for its side effect: a table registers on Base.metadata when its
    # module is imported, so course map tables would silently never be created
    # without this. Local to the function because that package imports Base from
    # here.
    import app.course_intelligence.models  # noqa: F401

    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)

    with engine.begin() as connection:
        # HNSW gives better recall/latency than IVFFlat and needs no training
        # pass, which matters because an index here starts empty and grows.
        connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw "
                "ON retrieval_chunks USING hnsw (embedding vector_cosine_ops)"
            )
        )
