"""Retrieval persistence."""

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

# So chunks from different strategies stay distinguishable and regenerable.
CHUNKING_VERSION = "1.0.0"


class Base(DeclarativeBase):
    pass


class IndexState(str, Enum):
    """Lifecycle of a material's retrieval index."""

    PENDING = "pending"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    READY = "ready"
    PARTIAL = "partial"
    FAILED = "failed"
    STALE = "stale"


class ChunkStatus(str, Enum):
    """Whether a chunk participates in retrieval."""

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

    # With the version columns, makes reindexing idempotent: same input, no-op.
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
    """A searchable piece of course material, traceable to its source units."""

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

    # A chunk spanning pages 12 and 13 cites both: one would be partial evidence.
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

    # A chunk can be perfectly extracted and hold almost nothing, which the
    # evidence resolver needs in order to tell a mention from an explanation.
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
        # The filter that must never be optional.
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
    """Create the extension, tables and vector index."""
    # Imported for its side effect: course map tables would never be created.
    # Local to the function because that package imports Base from here.
    import app.course_intelligence.models  # noqa: F401

    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)

    with engine.begin() as connection:
        # Better recall/latency than IVFFlat, and no training pass on an empty index.
        connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw "
                "ON retrieval_chunks USING hnsw (embedding vector_cosine_ops)"
            )
        )
