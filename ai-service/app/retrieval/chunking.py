"""Structure-aware retrieval chunking.

Turns Phase 1 source units into searchable chunks. Two rules govern everything
here, and both exist to protect the citation guarantee:

1. **Chunking joins evidence; it never creates it.** A slide reading
   "Arithmetic Operations" produces a chunk saying exactly that. Nothing in this
   module calls a model, so sparse material cannot be enriched into looking
   richer than it is.
2. **A chunk never spans two materials**, and it carries every locator it drew
   on. Content from pages 12 and 13 cites both, because citing one would point
   the student at partial evidence.

Structure leads, size follows. Units are grouped by heading and sequence first;
size limits only split what is too large to retrieve well. Packing unrelated
sections together to hit a token target would produce chunks that match queries
they cannot actually answer.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from uuid import UUID

from app.core.enums import MaterialType, ProvenanceType
from app.documents.source_units import (
    ContentType,
    LocatorType,
    SourceUnit,
)

CHUNKING_VERSION = "1.0.0"

# Sizes are in characters rather than tokens: token counts vary by model, and
# an approximate bound is all that structure-led chunking needs. Roughly four
# characters per token puts the target near 250 tokens.
TARGET_CHARS = 1000
MAX_CHARS = 1600
MIN_CHARS = 120

# Overlap repeats the tail of one chunk at the head of the next so a definition
# split across a boundary is findable from either side. Kept small: too much
# overlap returns near-duplicate results that crowd out other evidence.
OVERLAP_CHARS = 120

_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# Content types whose meaning depends on staying whole. Splitting a table or a
# formula mid-way produces a fragment that is worse than useless as evidence.
_ATOMIC_TYPES = {ContentType.TABLE, ContentType.FORMULA, ContentType.CODE}


@dataclass
class ChunkDraft:
    """A chunk before it is persisted.

    Holds every locator and source unit it derives from, so the stored row can
    cite all of them.
    """

    text: str
    source_unit_uuids: list[UUID]
    locator_type: LocatorType
    locator_values: list[int]
    heading: str | None
    heading_path: str | None
    sequence_start: int
    sequence_end: int
    confidence: float
    reliability: str
    extraction_method: str
    content_type: str
    material_uuid: UUID
    course_uuid: UUID
    # What kind of material this came from. Carried so retrieval can tell a
    # syllabus from a lecture: an outline proves a topic is in scope, while
    # only teaching material proves it can be learned.
    material_type: MaterialType
    provenance_type: ProvenanceType
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def character_count(self) -> int:
        return len(self.text)

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def token_estimate(self) -> int:
        """Rough token count. Exact counts need the model tokenizer."""
        return max(1, len(self.text) // 4)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def embedding_text(self) -> str:
        """Text sent to the embedding model.

        May prepend structural metadata taken from the document itself, which
        measurably improves retrieval on short units. It never adds academic
        content: every word here already exists in the source or its structure.
        """
        parts = []
        if self.heading_path:
            parts.append(f"Section: {self.heading_path}")
        parts.append(self.text)
        return "\n".join(parts)


def _same_group(previous: SourceUnit, current: SourceUnit) -> bool:
    """Whether two units belong together in one chunk.

    Requires the same material, an explicit shared heading, and adjacency in
    both sequence and locator.

    A shared heading of None does NOT count as shared: pages with no detected
    heading are unrelated pages, not one section. Treating them as a group
    merges a whole document into a single chunk and, worse, drags every page
    down to the weakest page's confidence.
    """
    if previous.material_uuid != current.material_uuid:
        return False
    if not previous.heading_path or previous.heading_path != current.heading_path:
        return False
    if current.sequence != previous.sequence + 1:
        return False

    # Locators must also be adjacent. A heading repeated on pages 2 and 9 is not
    # continuous content, and a chunk citing both would point at a gap.
    if previous.locator_value is not None and current.locator_value is not None:
        return current.locator_value - previous.locator_value <= 1
    return True


def _is_atomic(unit: SourceUnit) -> bool:
    return unit.content_type in _ATOMIC_TYPES


def _split_oversized(text: str) -> list[str]:
    """Split text too large to retrieve well, at the largest boundary available.

    Paragraph first, then sentence, then whitespace. A chunk that starts
    mid-sentence retrieves poorly and reads as broken evidence when cited.
    """
    if len(text) <= MAX_CHARS:
        return [text]

    pieces: list[str] = []
    current: list[str] = []
    size = 0

    for block in [p.strip() for p in _PARAGRAPH.split(text) if p.strip()]:
        if current and size + len(block) > TARGET_CHARS:
            pieces.append("\n\n".join(current))
            current, size = [], 0
        current.append(block)
        size += len(block)
    if current:
        pieces.append("\n\n".join(current))

    refined: list[str] = []
    for piece in pieces:
        if len(piece) <= MAX_CHARS:
            refined.append(piece)
            continue
        refined.extend(_split_by_sentence(piece))
    return refined


def _split_by_sentence(text: str) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    pieces: list[str] = []
    current: list[str] = []
    size = 0

    for sentence in sentences:
        if current and size + len(sentence) > TARGET_CHARS:
            pieces.append(" ".join(current))
            current, size = [], 0
        current.append(sentence)
        size += len(sentence)
    if current:
        pieces.append(" ".join(current))

    # A single sentence beyond the ceiling still has to come apart somewhere.
    final: list[str] = []
    for piece in pieces:
        if len(piece) <= MAX_CHARS:
            final.append(piece)
            continue
        words = piece.split()
        buffer: list[str] = []
        length = 0
        for word in words:
            if length + len(word) > TARGET_CHARS and buffer:
                final.append(" ".join(buffer))
                buffer, length = [], 0
            buffer.append(word)
            length += len(word) + 1
        if buffer:
            final.append(" ".join(buffer))
    return final


def _draft_from(
    units: list[SourceUnit], text: str, provenance: ProvenanceType
) -> ChunkDraft:
    """Build one draft from the units that contributed to it."""
    first = units[0]
    locators = sorted({u.locator_value for u in units if u.locator_value is not None})

    return ChunkDraft(
        text=text,
        source_unit_uuids=[u.uuid for u in units],
        locator_type=first.locator_type,
        locator_values=locators,
        heading=first.heading,
        heading_path=first.heading_path,
        sequence_start=min(u.sequence for u in units),
        sequence_end=max(u.sequence for u in units),
        # The weakest contributing unit sets the chunk's confidence: a chunk is
        # only as trustworthy as its least reliable evidence.
        confidence=min(u.extraction_confidence for u in units),
        reliability=min(
            (u.reliability() for u in units), key=lambda band: _RELIABILITY_ORDER[band]
        ).value,
        extraction_method=(
            "ocr"
            if any(u.extraction_method.value == "ocr" for u in units)
            else "native"
        ),
        content_type=first.content_type.value,
        material_uuid=first.material_uuid,
        course_uuid=first.course_uuid,
        material_type=first.material_type,
        provenance_type=provenance,
        metadata={
            "unit_count": len(units),
            "word_count": len(text.split()),
            "from_ocr": any(u.extraction_method.value == "ocr" for u in units),
        },
    )


_RELIABILITY_ORDER = {}


def _init_reliability_order() -> None:
    from app.documents.source_units import ReliabilityBand

    _RELIABILITY_ORDER.update(
        {
            ReliabilityBand.UNUSABLE: 0,
            ReliabilityBand.LOW: 1,
            ReliabilityBand.MEDIUM: 2,
            ReliabilityBand.HIGH: 3,
        }
    )


_init_reliability_order()


def chunk_source_units(
    units: list[SourceUnit],
    provenance_type: ProvenanceType = ProvenanceType.LECTURER_SOURCE,
) -> list[ChunkDraft]:
    """Group source units into retrieval chunks.

    Small adjacent units under the same heading are combined so that a title
    slide and its example form one piece of usable evidence. Large units are
    split. Neither operation adds or removes content.
    """
    if not units:
        return []

    ordered = sorted(units, key=lambda u: (str(u.material_uuid), u.sequence))
    drafts: list[ChunkDraft] = []
    group: list[SourceUnit] = []

    def flush() -> None:
        if not group:
            return
        text = "\n\n".join(u.normalized_text for u in group).strip()
        if not text:
            group.clear()
            return
        for piece in _split_oversized(text):
            drafts.append(_draft_from(group, piece, provenance_type))
        group.clear()

    for unit in ordered:
        if not unit.normalized_text.strip():
            continue

        if not group:
            group.append(unit)
            continue

        combined = sum(len(u.normalized_text) for u in group) + len(
            unit.normalized_text
        )
        can_group = (
            _same_group(group[-1], unit)
            and not _is_atomic(unit)
            and not _is_atomic(group[-1])
            and combined <= TARGET_CHARS
        )

        if can_group:
            group.append(unit)
        else:
            flush()
            group.append(unit)

    flush()
    return _apply_overlap(drafts)


def _apply_overlap(drafts: list[ChunkDraft]) -> list[ChunkDraft]:
    """Prefix each chunk with the tail of the previous one from the same material.

    Overlap only applies within a material and within a heading, so context
    never bleeds between unrelated sections or across files.
    """
    if len(drafts) < 2 or OVERLAP_CHARS <= 0:
        return drafts

    for previous, current in zip(drafts, drafts[1:], strict=False):
        if previous.material_uuid != current.material_uuid:
            continue
        if previous.heading_path != current.heading_path:
            continue

        tail = previous.text[-OVERLAP_CHARS:]
        space = tail.find(" ")
        if space != -1:
            tail = tail[space + 1 :]
        if tail:
            current.text = f"{tail} {current.text}".strip()
    return drafts
