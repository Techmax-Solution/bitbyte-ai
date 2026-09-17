"""Chunking.

Splits extracted pages into retrieval-sized pieces. A whole page is too coarse
to retrieve against - a 4,500-character page answering one question buries the
relevant sentence in noise and wastes the model's context - while a 16-character
slide is already smaller than any useful chunk.

Two rules are not negotiable:

1. **A chunk never spans a page or slide boundary.** Its citation must name one
   page the student can open; a chunk covering pages 6 and 7 cannot be verified
   in one click.
2. **Splits happen at the largest natural boundary available.** Paragraph first,
   then sentence, and only then a hard character cut. A chunk starting mid-
   sentence retrieves badly and reads as broken evidence when cited.

Overlap exists because a fact can straddle a boundary. Without it, a definition
split across two chunks matches neither well.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.extraction.base import ExtractedUnit

# Target size in characters. Chosen against real material: the median extracted
# page here runs 1,600-2,600 characters, so this keeps a dense page to two or
# three chunks while leaving a slide or a short section whole.
TARGET_CHARS = 900

# Below this a chunk carries too little to retrieve on its own and is merged
# with its neighbour instead.
MIN_CHARS = 200

# Hard ceiling. A chunk beyond this dilutes its own embedding regardless of
# where the natural boundaries fall.
MAX_CHARS = 1400

# Characters of the previous chunk repeated at the start of the next, so a fact
# straddling a boundary is still findable from either side.
OVERLAP_CHARS = 120

_PARAGRAPH = re.compile(r"\n\s*\n")
# Sentence end followed by whitespace. Deliberately simple: abbreviations will
# occasionally split wrongly, and the cost of that is a slightly odd boundary,
# not a wrong citation.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TextChunk:
    """A retrieval-sized piece of one page, slide or section."""

    text: str
    page_or_slide: int
    section: str | None
    confidence: float
    ordinal: int
    metadata: dict[str, object]

    @property
    def char_count(self) -> int:
        return len(self.text)


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in _PARAGRAPH.split(text) if p.strip()]


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _hard_split(text: str, limit: int) -> list[str]:
    """Last resort for a block with no usable boundary.

    Splits on whitespace rather than mid-word, so a chunk never ends in a
    fragment of a term someone might search for.
    """
    words = text.split()
    parts: list[str] = []
    current: list[str] = []
    size = 0

    for word in words:
        if size + len(word) + 1 > limit and current:
            parts.append(" ".join(current))
            current, size = [], 0
        current.append(word)
        size += len(word) + 1

    if current:
        parts.append(" ".join(current))
    return parts


def _pack(blocks: list[str], separator: str) -> list[str]:
    """Combine blocks into pieces close to the target size.

    Packs greedily rather than splitting evenly, because keeping whole
    paragraphs together matters more than uniform chunk sizes.
    """
    packed: list[str] = []
    current: list[str] = []
    size = 0

    for block in blocks:
        addition = len(block) + (len(separator) if current else 0)
        if current and size + addition > TARGET_CHARS:
            packed.append(separator.join(current))
            current, size = [], 0
            addition = len(block)
        current.append(block)
        size += addition

    if current:
        packed.append(separator.join(current))
    return packed


def _split_text(text: str) -> list[str]:
    """Break one page's text into target-sized pieces at natural boundaries."""
    if len(text) <= MAX_CHARS:
        return [text]

    pieces = _pack(_split_paragraphs(text), "\n\n")

    # A paragraph longer than the ceiling still needs breaking, so refine any
    # oversized piece by sentence, then by words as a last resort.
    refined: list[str] = []
    for piece in pieces:
        if len(piece) <= MAX_CHARS:
            refined.append(piece)
            continue
        by_sentence = _pack(_split_sentences(piece), " ")
        for part in by_sentence:
            refined.extend(
                [part] if len(part) <= MAX_CHARS else _hard_split(part, TARGET_CHARS)
            )

    return _merge_runts(refined)


def _merge_runts(pieces: list[str]) -> list[str]:
    """Fold undersized pieces into a neighbour.

    A 40-character chunk retrieves poorly and produces a citation to almost
    nothing, so it belongs with the text around it.
    """
    if len(pieces) < 2:
        return pieces

    merged: list[str] = []
    for piece in pieces:
        if merged and len(piece) < MIN_CHARS and len(merged[-1]) + len(piece) <= MAX_CHARS:
            merged[-1] = f"{merged[-1]}\n\n{piece}"
        else:
            merged.append(piece)
    return merged


def _with_overlap(pieces: list[str]) -> list[str]:
    """Prefix each piece with the tail of the one before.

    A definition split across a boundary otherwise matches neither chunk well.
    The overlap starts at a word boundary so it never begins mid-term.
    """
    if len(pieces) < 2 or OVERLAP_CHARS <= 0:
        return pieces

    out = [pieces[0]]
    for previous, piece in zip(pieces, pieces[1:], strict=False):
        tail = previous[-OVERLAP_CHARS:]
        # Trim to the first space so the overlap starts on a whole word.
        space = tail.find(" ")
        if space != -1:
            tail = tail[space + 1 :]
        out.append(f"{tail} {piece}".strip() if tail else piece)
    return out


def chunk_unit(unit: ExtractedUnit) -> list[TextChunk]:
    """Split one extracted page, slide or section into retrievable chunks.

    Every chunk keeps the unit's page number, section and confidence, because
    those are what make it citable. A small unit is returned whole: a slide
    holding twenty words is already the right size.
    """
    pieces = _with_overlap(_split_text(unit.text))

    return [
        TextChunk(
            text=piece,
            page_or_slide=unit.page_or_slide,
            section=unit.section,
            confidence=unit.confidence,
            ordinal=ordinal,
            metadata={
                **unit.metadata,
                # Position within the page, so several chunks from one page can
                # be ordered and shown in sequence.
                "chunk_ordinal": ordinal,
                "chunks_in_unit": len(pieces),
            },
        )
        for ordinal, piece in enumerate(pieces)
    ]


def chunk_units(units: list[ExtractedUnit]) -> list[TextChunk]:
    """Chunk every extracted unit, preserving document order."""
    return [chunk for unit in units for chunk in chunk_unit(unit)]
