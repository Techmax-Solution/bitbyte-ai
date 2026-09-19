"""Indexing pipeline."""

from __future__ import annotations

import time
from uuid import UUID

import structlog
from sqlalchemy import func, select, text, update
from sqlalchemy.orm import Session

from app.core.enums import ProvenanceType
from app.documents.source_units import ProcessedDocument, SourceUnit
from app.providers.embeddings import (
    EmbeddingProvider,
    EmbeddingUnavailable,
    get_embedding_provider,
)
from app.retrieval.chunking import CHUNKING_VERSION, ChunkDraft, chunk_source_units
from app.retrieval.models import (
    ChunkStatus,
    IndexState,
    RetrievalChunk,
    RetrievalIndex,
)

logger = structlog.get_logger(__name__)

# Large enough to amortise overhead, small enough that one failure is cheap.
EMBEDDING_BATCH_SIZE = 64


class IndexingResult:
    """Outcome of one indexing run."""

    def __init__(
        self,
        index: RetrievalIndex,
        chunk_count: int,
        embedded_count: int,
        duration_seconds: float,
        reused: bool = False,
    ) -> None:
        self.index = index
        self.chunk_count = chunk_count
        self.embedded_count = embedded_count
        self.duration_seconds = duration_seconds
        self.reused = reused

    @property
    def state(self) -> str:
        return self.index.state


def _supersede_existing(
    session: Session, course_uuid: UUID, material_uuid: UUID
) -> None:
    """Retire any previous index for this material."""
    session.execute(
        update(RetrievalChunk)
        .where(
            RetrievalChunk.material_uuid == material_uuid,
            RetrievalChunk.course_uuid == course_uuid,
            RetrievalChunk.status == ChunkStatus.ACTIVE.value,
        )
        .values(status=ChunkStatus.SUPERSEDED.value)
    )
    session.execute(
        update(RetrievalIndex)
        .where(
            RetrievalIndex.material_uuid == material_uuid,
            RetrievalIndex.course_uuid == course_uuid,
            RetrievalIndex.state != IndexState.STALE.value,
        )
        .values(state=IndexState.STALE.value)
    )


def find_reusable_index(
    session: Session,
    course_uuid: UUID,
    material_uuid: UUID,
    file_hash: str,
    embedding_model: str,
) -> RetrievalIndex | None:
    """An existing ready index for identical input at identical versions."""
    return session.scalars(
        select(RetrievalIndex).where(
            RetrievalIndex.course_uuid == course_uuid,
            RetrievalIndex.material_uuid == material_uuid,
            RetrievalIndex.file_hash == file_hash,
            RetrievalIndex.chunking_version == CHUNKING_VERSION,
            RetrievalIndex.embedding_model == embedding_model,
            RetrievalIndex.state == IndexState.READY.value,
        )
    ).first()


def _persist_chunks(
    session: Session, index: RetrievalIndex, drafts: list[ChunkDraft]
) -> list[RetrievalChunk]:
    """Write chunks, then build their lexical search vectors in the database."""
    rows = [
        RetrievalChunk(
            index_uuid=index.uuid,
            course_uuid=draft.course_uuid,
            material_uuid=draft.material_uuid,
            processed_document_uuid=index.processed_document_uuid,
            source_unit_uuids=list(draft.source_unit_uuids),
            chunk_text=draft.text,
            embedding_text=draft.embedding_text(),
            heading=draft.heading,
            heading_path=draft.heading_path,
            locator_type=draft.locator_type.value,
            locator_values=list(draft.locator_values),
            sequence_start=draft.sequence_start,
            sequence_end=draft.sequence_end,
            token_count=draft.token_estimate,
            character_count=draft.character_count,
            content_hash=draft.content_hash,
            extraction_confidence=draft.confidence,
            reliability=draft.reliability,
            extraction_method=draft.extraction_method,
            material_type=draft.material_type.value,
            provenance_type=draft.provenance_type.value,
            word_count=draft.word_count,
            content_type=draft.content_type,
            chunking_version=CHUNKING_VERSION,
            metadata_json=dict(draft.metadata),
        )
        for draft in drafts
    ]
    session.add_all(rows)
    session.flush()

    # Same analyser for indexing and querying; a mismatch breaks lexical recall.
    session.execute(
        text(
            "UPDATE retrieval_chunks "
            "SET search_vector = to_tsvector('english', chunk_text) "
            "WHERE index_uuid = :index_uuid"
        ),
        {"index_uuid": index.uuid},
    )
    return rows


def _embed_chunks(
    session: Session,
    chunks: list[RetrievalChunk],
    provider: EmbeddingProvider,
) -> int:
    """Embed chunks in batches, tolerating partial failure."""
    embedded = 0
    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
        try:
            result = provider.embed([chunk.embedding_text for chunk in batch])
        except EmbeddingUnavailable as exc:
            logger.warning(
                "indexing.embedding_batch_failed",
                reason=str(exc),
                batch_size=len(batch),
            )
            continue

        for chunk, vector in zip(batch, result.vectors, strict=False):
            chunk.embedding = vector
            chunk.embedding_model = result.model
            chunk.embedding_version = result.model
            embedded += 1

        session.flush()
    return embedded


def index_material(
    session: Session,
    units: list[SourceUnit],
    document: ProcessedDocument,
    provenance_type: ProvenanceType = ProvenanceType.LECTURER_SOURCE,
    provider: EmbeddingProvider | None = None,
    force: bool = False,
) -> IndexingResult:
    """Build the retrieval index for one processed material."""
    started = time.perf_counter()
    provider = provider or get_embedding_provider()

    if not force:
        existing = find_reusable_index(
            session,
            document.course_uuid,
            document.material_uuid,
            document.file_hash,
            provider.model,
        )
        if existing is not None:
            logger.info(
                "indexing.reused",
                material_uuid=str(document.material_uuid),
                index_uuid=str(existing.uuid),
            )
            return IndexingResult(
                index=existing,
                chunk_count=existing.chunk_count,
                embedded_count=existing.embedded_count,
                duration_seconds=time.perf_counter() - started,
                reused=True,
            )

    _supersede_existing(session, document.course_uuid, document.material_uuid)

    index = RetrievalIndex(
        course_uuid=document.course_uuid,
        material_uuid=document.material_uuid,
        processed_document_uuid=document.uuid,
        state=IndexState.CHUNKING.value,
        chunking_version=CHUNKING_VERSION,
        extractor_version=document.extractor_version,
        embedding_model=provider.model,
        embedding_dimensions=provider.dimensions,
        file_hash=document.file_hash,
    )
    session.add(index)
    session.flush()

    drafts = chunk_source_units(units, provenance_type)
    if not drafts:
        index.state = IndexState.FAILED.value
        index.failure_code = "no_indexable_content"
        session.flush()
        return IndexingResult(index, 0, 0, time.perf_counter() - started)

    chunks = _persist_chunks(session, index, drafts)

    index.state = IndexState.EMBEDDING.value
    session.flush()
    embedded = _embed_chunks(session, chunks, provider)

    index.chunk_count = len(chunks)
    index.embedded_count = embedded
    # Lexical search still works; semantic recall is incomplete and says so.
    index.state = (
        IndexState.READY.value if embedded == len(chunks) else IndexState.PARTIAL.value
    )
    session.flush()

    duration = time.perf_counter() - started
    logger.info(
        "indexing.completed",
        material_uuid=str(document.material_uuid),
        index_uuid=str(index.uuid),
        chunks=len(chunks),
        embedded=embedded,
        state=index.state,
        embedding_model=provider.model,
        duration_seconds=round(duration, 3),
    )
    return IndexingResult(index, len(chunks), embedded, duration)


def invalidate_material(
    session: Session, course_uuid: UUID, material_uuid: UUID
) -> int:
    """Remove a material from active retrieval after deletion or replacement."""
    result = session.execute(
        update(RetrievalChunk)
        .where(
            RetrievalChunk.course_uuid == course_uuid,
            RetrievalChunk.material_uuid == material_uuid,
            RetrievalChunk.status == ChunkStatus.ACTIVE.value,
        )
        .values(status=ChunkStatus.DELETED.value)
    )
    session.execute(
        update(RetrievalIndex)
        .where(
            RetrievalIndex.course_uuid == course_uuid,
            RetrievalIndex.material_uuid == material_uuid,
        )
        .values(state=IndexState.STALE.value)
    )
    session.flush()

    affected = result.rowcount or 0
    logger.info(
        "indexing.invalidated",
        material_uuid=str(material_uuid),
        chunks_removed=affected,
    )
    return affected


def active_chunk_count(session: Session, course_uuid: UUID) -> int:
    """How many chunks are currently searchable for a course."""
    return session.scalar(
        select(func.count())
        .select_from(RetrievalChunk)
        .where(
            RetrievalChunk.course_uuid == course_uuid,
            RetrievalChunk.status == ChunkStatus.ACTIVE.value,
        )
    ) or 0
