"""Hybrid retrieval.

Combines semantic and lexical search, because neither alone is sufficient for
course material:

- **Vector search** finds "how do I combine two tables?" in a lecture that says
  "join operations merge relations", where no words are shared.
- **Lexical search** finds `SELECT`, `O(n^2)`, a course code or a lecturer's
  particular phrasing, where the exact token is the point and an embedding
  blurs it.

Results are merged with Reciprocal Rank Fusion. RRF is used rather than a
weighted score blend because vector distances and text-rank scores are not on
comparable scales; fusing by *rank* avoids inventing a conversion between them.

Course scope is applied in SQL, before ranking. It is never a post-filter: a
vector from another course must not be able to reach the ranking stage at all.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from uuid import UUID

import structlog
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.providers.embeddings import (
    EmbeddingProvider,
    EmbeddingUnavailable,
    get_embedding_provider,
)
from app.retrieval.models import ChunkStatus, RetrievalChunk

logger = structlog.get_logger(__name__)

# RRF constant. 60 is the value from the original paper and is deliberately
# large relative to typical result counts: it flattens the contribution of rank
# position so a result ranked first in one retriever cannot dominate outright.
RRF_K = 60

# Candidates pulled from each retriever before fusion. Wider than the final
# top_k so a result ranked poorly by one method can still surface via the other.
CANDIDATE_MULTIPLIER = 4


@dataclass
class SearchFilters:
    """Constraints applied before ranking.

    `course_uuid` is required by construction rather than optional, because an
    unscoped search is never a legitimate request in this product.
    """

    course_uuid: UUID
    material_uuids: list[UUID] | None = None
    material_types: list[str] | None = None
    provenance_types: list[str] | None = None
    min_reliability: str | None = None
    # Excludes text that was read badly. Used when an answer must be defensible,
    # not merely plausible.
    assessment_safe_only: bool = False


@dataclass
class SearchResult:
    """One retrieved chunk with the evidence needed to cite and judge it."""

    chunk_uuid: UUID
    material_uuid: UUID
    course_uuid: UUID
    source_unit_uuids: list[UUID]

    text: str
    heading: str | None
    heading_path: str | None
    locator_type: str
    locator_values: list[int]

    score: float
    vector_rank: int | None = None
    lexical_rank: int | None = None

    extraction_confidence: float = 0.0
    reliability: str = "high"
    extraction_method: str = "native"
    provenance_type: str = "lecturer_source"
    material_type: str = "pdf"
    content_type: str = "paragraph"
    word_count: int = 0
    metadata: dict[str, object] = field(default_factory=dict)

    def citation(self) -> str:
        """Truthful pointer into the source.

        Reports every locator the chunk drew on, and falls back to the heading
        path where the format has no pages rather than inventing one.
        """
        if self.locator_type == "section" or not self.locator_values:
            return self.heading_path or self.heading or "section"
        unit = "slide" if self.locator_type == "slide" else "page"
        if len(self.locator_values) == 1:
            return f"{unit} {self.locator_values[0]}"
        joined = ", ".join(str(v) for v in self.locator_values)
        return f"{unit}s {joined}"

    @property
    def is_low_confidence(self) -> bool:
        return self.reliability in {"low", "unusable"}


_RELIABILITY_RANK = {"unusable": 0, "low": 1, "medium": 2, "high": 3}


def _row_to_result(row, score: float) -> SearchResult:
    return SearchResult(
        chunk_uuid=row.uuid,
        material_uuid=row.material_uuid,
        course_uuid=row.course_uuid,
        source_unit_uuids=list(row.source_unit_uuids or []),
        text=row.chunk_text,
        heading=row.heading,
        heading_path=row.heading_path,
        locator_type=row.locator_type,
        locator_values=list(row.locator_values or []),
        score=score,
        extraction_confidence=row.extraction_confidence,
        reliability=row.reliability,
        extraction_method=row.extraction_method,
        provenance_type=row.provenance_type,
        material_type=row.material_type,
        content_type=row.content_type,
        word_count=row.word_count,
        metadata=dict(row.metadata_json or {}),
    )


def _apply_filters(statement, filters: SearchFilters):
    """Narrow a query to the requested scope.

    Course scope and active status are applied unconditionally. Everything else
    is optional refinement.
    """
    statement = statement.where(
        RetrievalChunk.course_uuid == filters.course_uuid,
        RetrievalChunk.status == ChunkStatus.ACTIVE.value,
    )

    if filters.material_uuids:
        statement = statement.where(
            RetrievalChunk.material_uuid.in_(filters.material_uuids)
        )
    if filters.material_types:
        statement = statement.where(
            RetrievalChunk.material_type.in_(filters.material_types)
        )
    if filters.provenance_types:
        statement = statement.where(
            RetrievalChunk.provenance_type.in_(filters.provenance_types)
        )
    if filters.min_reliability:
        threshold = _RELIABILITY_RANK.get(filters.min_reliability, 0)
        allowed = [
            band for band, rank in _RELIABILITY_RANK.items() if rank >= threshold
        ]
        statement = statement.where(RetrievalChunk.reliability.in_(allowed))
    if filters.assessment_safe_only:
        from app.core.config import get_settings

        statement = statement.where(
            RetrievalChunk.extraction_confidence
            >= get_settings().assessment_confidence_threshold
        )
    return statement


def vector_search(
    session: Session,
    query_vector: list[float],
    filters: SearchFilters,
    limit: int,
) -> list[tuple[RetrievalChunk, float]]:
    """Nearest chunks by cosine distance, within scope."""
    statement = select(
        RetrievalChunk,
        RetrievalChunk.embedding.cosine_distance(query_vector).label("distance"),
    ).where(RetrievalChunk.embedding.isnot(None))
    statement = _apply_filters(statement, filters)
    statement = statement.order_by("distance").limit(limit)

    return [(row[0], float(row[1])) for row in session.execute(statement).all()]


def lexical_search(
    session: Session,
    query: str,
    filters: SearchFilters,
    limit: int,
) -> list[tuple[RetrievalChunk, float]]:
    """Best chunks by full-text rank, within scope.

    Uses websearch_to_tsquery so a student's natural phrasing is parsed safely:
    it never raises on odd punctuation, unlike to_tsquery, and it accepts
    quoted phrases.
    """
    if not query.strip():
        return []

    # websearch_to_tsquery parses a student's natural phrasing safely: it never
    # raises on odd punctuation, unlike to_tsquery, and understands quoted
    # phrases. The query is bound as a parameter, never interpolated.
    rank = func.ts_rank(
        RetrievalChunk.search_vector,
        func.websearch_to_tsquery("english", query),
    )

    statement = select(RetrievalChunk, rank.label("rank")).where(
        RetrievalChunk.search_vector.op("@@")(
            func.websearch_to_tsquery("english", query)
        )
    )
    statement = _apply_filters(statement, filters)
    statement = statement.order_by(rank.desc()).limit(limit)

    try:
        rows = session.execute(statement).all()
    except Exception as exc:  # noqa: BLE001 - a malformed query must not 500
        logger.warning("retrieval.lexical_failed", reason=type(exc).__name__)
        return []

    return [(row[0], float(row[1])) for row in rows]


def _fuse(
    vector_hits: list[tuple[RetrievalChunk, float]],
    lexical_hits: list[tuple[RetrievalChunk, float]],
) -> list[SearchResult]:
    """Merge two ranked lists with Reciprocal Rank Fusion.

    Each result scores 1/(k + rank) per list it appears in. A chunk found by
    both retrievers therefore outranks one found strongly by only one, which is
    the behaviour worth having: agreement between methods is the best available
    signal that a chunk is genuinely relevant.
    """
    scores: dict[UUID, float] = {}
    ranks: dict[UUID, tuple[int | None, int | None]] = {}
    rows: dict[UUID, RetrievalChunk] = {}

    for position, (chunk, _) in enumerate(vector_hits, start=1):
        scores[chunk.uuid] = scores.get(chunk.uuid, 0.0) + 1.0 / (RRF_K + position)
        rows[chunk.uuid] = chunk
        ranks[chunk.uuid] = (position, None)

    for position, (chunk, _) in enumerate(lexical_hits, start=1):
        scores[chunk.uuid] = scores.get(chunk.uuid, 0.0) + 1.0 / (RRF_K + position)
        rows[chunk.uuid] = chunk
        existing = ranks.get(chunk.uuid, (None, None))
        ranks[chunk.uuid] = (existing[0], position)

    results = []
    for chunk_uuid, score in sorted(scores.items(), key=lambda kv: -kv[1]):
        result = _row_to_result(rows[chunk_uuid], score)
        result.vector_rank, result.lexical_rank = ranks[chunk_uuid]
        results.append(result)
    return results


def _diversify(results: list[SearchResult], limit: int) -> list[SearchResult]:
    """Avoid returning several near-identical chunks from one place.

    Caps how many results come from a single source unit, so overlapping chunks
    from one paragraph cannot crowd out other evidence. The cap is not applied
    when there is nothing else to return: forcing diversity would be worse than
    admitting only one source supports the answer.
    """
    if len(results) <= limit:
        return results

    seen_units: dict[UUID, int] = {}
    selected: list[SearchResult] = []
    deferred: list[SearchResult] = []

    for result in results:
        key = (
            result.source_unit_uuids[0]
            if result.source_unit_uuids
            else result.chunk_uuid
        )
        count = seen_units.get(key, 0)
        if count >= 2:
            deferred.append(result)
            continue
        seen_units[key] = count + 1
        selected.append(result)
        if len(selected) == limit:
            return selected

    # Backfill from the deferred pool rather than returning fewer results.
    selected.extend(deferred[: limit - len(selected)])
    return selected


def search(
    session: Session,
    query: str,
    filters: SearchFilters,
    top_k: int = 8,
    provider: EmbeddingProvider | None = None,
) -> list[SearchResult]:
    """Course-scoped hybrid retrieval.

    Returns an empty list when nothing matches, which is a legitimate outcome
    rather than an error: the evidence resolver treats it as insufficient
    evidence.
    """
    started = time.perf_counter()
    provider = provider or get_embedding_provider()
    candidate_limit = max(top_k * CANDIDATE_MULTIPLIER, top_k)

    vector_hits: list[tuple[RetrievalChunk, float]] = []
    try:
        query_vector = provider.embed([_normalise_query(query)]).vectors[0]
        vector_hits = vector_search(session, query_vector, filters, candidate_limit)
    except (EmbeddingUnavailable, IndexError) as exc:
        # Lexical search alone is degraded but still useful, so a provider
        # outage narrows recall rather than failing the request.
        logger.warning("retrieval.vector_unavailable", reason=str(exc))

    lexical_hits = lexical_search(session, query, filters, candidate_limit)
    fused = _fuse(vector_hits, lexical_hits)
    results = _diversify(fused, top_k)

    logger.info(
        "retrieval.completed",
        course_uuid=str(filters.course_uuid),
        vector_hits=len(vector_hits),
        lexical_hits=len(lexical_hits),
        returned=len(results),
        duration_seconds=round(time.perf_counter() - started, 4),
    )
    return results


def _normalise_query(query: str) -> str:
    """Safe query cleanup.

    Whitespace only. The student's question is never rewritten into a different
    question, and no model expands it with assumed concepts, because either
    would change what counts as supporting evidence.
    """
    return " ".join(query.split())
