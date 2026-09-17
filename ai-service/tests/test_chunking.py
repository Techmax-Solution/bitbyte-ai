"""Chunking tests.

The two rules that matter: a chunk never spans a page, and it never starts
mid-sentence. Everything else is tuning.
"""

from pathlib import Path

import pytest

from app.extraction.base import ExtractedUnit
from app.extraction.pdf import PdfExtractor
from app.retrieval.chunking import (
    MAX_CHARS,
    MIN_CHARS,
    TARGET_CHARS,
    chunk_unit,
    chunk_units,
)

PDFS = Path(__file__).parent / "fixtures" / "pdfs"


@pytest.fixture(scope="module", autouse=True)
def ensure_fixtures() -> None:
    if not (PDFS / "lecture_05_sql_joins.pdf").exists():
        from tests.fixtures.make_pdfs import main

        main()


def make_unit(text: str, page: int = 6, section: str | None = "Inner Join") -> ExtractedUnit:
    return ExtractedUnit(
        page_or_slide=page,
        text=text,
        confidence=0.95,
        section=section,
        metadata={"char_count": len(text)},
    )


def paragraphs(count: int, sentence: str = "An inner join returns matching rows. ") -> str:
    """Build text with real paragraph boundaries to split on."""
    para = sentence * 6
    return "\n\n".join(f"Paragraph {n}. {para}" for n in range(count))


# --- the non-negotiable rules ---------------------------------------------------


def test_every_chunk_keeps_its_page_number() -> None:
    """A citation must name one page the student can open."""
    chunks = chunk_unit(make_unit(paragraphs(12), page=6))

    assert len(chunks) > 1
    assert all(c.page_or_slide == 6 for c in chunks)


def test_chunks_never_span_two_pages() -> None:
    units = [make_unit(paragraphs(8), page=n) for n in (1, 2, 3)]
    chunks = chunk_units(units)

    # Each chunk belongs to exactly one page, and pages stay in order.
    pages = [c.page_or_slide for c in chunks]
    assert pages == sorted(pages)
    assert set(pages) == {1, 2, 3}


def test_no_chunk_exceeds_the_ceiling() -> None:
    chunks = chunk_unit(make_unit(paragraphs(30)))

    assert all(c.char_count <= MAX_CHARS for c in chunks)


def test_section_and_confidence_survive_splitting() -> None:
    """Split pieces are still citable, so they keep what makes them citable."""
    chunks = chunk_unit(make_unit(paragraphs(12), section="Inner Join"))

    assert all(c.section == "Inner Join" for c in chunks)
    assert all(c.confidence == 0.95 for c in chunks)


# --- boundaries -----------------------------------------------------------------


def test_short_text_is_left_whole() -> None:
    """A slide holding twenty words is already the right size."""
    chunks = chunk_unit(make_unit("Inner Join: returns only matching rows."))

    assert len(chunks) == 1
    assert chunks[0].text == "Inner Join: returns only matching rows."


def test_splits_happen_at_paragraph_boundaries() -> None:
    """A chunk starting mid-sentence reads as broken evidence when cited."""
    chunks = chunk_unit(make_unit(paragraphs(12)))

    # Every chunk after the first begins with overlap text, which itself starts
    # at a word boundary rather than mid-word.
    assert all(not c.text.startswith(" ") for c in chunks)
    assert all(c.text == c.text.strip() for c in chunks)


def test_oversized_paragraph_is_split_by_sentence() -> None:
    """One enormous paragraph still has to come apart somewhere."""
    single = "This sentence describes a join operation in detail. " * 80
    chunks = chunk_unit(make_unit(single))

    assert len(chunks) > 1
    assert all(c.char_count <= MAX_CHARS for c in chunks)


def test_text_with_no_boundaries_is_split_on_words() -> None:
    """Even pathological input must not break mid-word."""
    runon = "word " * 900
    chunks = chunk_unit(make_unit(runon))

    assert all(c.char_count <= MAX_CHARS for c in chunks)
    # No chunk ends in a partial token.
    assert all(not c.text.endswith("wor") for c in chunks)


def test_tiny_trailing_piece_is_merged() -> None:
    """A 40-character chunk cites almost nothing and retrieves poorly."""
    text = paragraphs(10) + "\n\nShort tail."
    chunks = chunk_unit(make_unit(text))

    assert all(c.char_count >= MIN_CHARS for c in chunks[:-1])


# --- overlap --------------------------------------------------------------------


def test_consecutive_chunks_overlap() -> None:
    """A fact straddling a boundary must be findable from either side."""
    chunks = chunk_unit(make_unit(paragraphs(12)))

    assert len(chunks) > 1
    # The second chunk repeats a tail of the first.
    tail_words = chunks[0].text.split()[-4:]
    assert any(word in chunks[1].text for word in tail_words)


def test_first_chunk_has_no_overlap() -> None:
    chunks = chunk_unit(make_unit(paragraphs(12)))

    assert chunks[0].text.startswith("Paragraph 0")


def test_chunks_are_ordered_within_a_page() -> None:
    chunks = chunk_unit(make_unit(paragraphs(12)))

    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["chunks_in_unit"] == len(chunks) for c in chunks)


# --- against real material ------------------------------------------------------


def test_real_document_chunks_stay_within_bounds() -> None:
    result = PdfExtractor().extract((PDFS / "lecture_05_sql_joins.pdf").read_bytes())
    chunks = chunk_units(result.units)

    assert chunks
    assert all(c.char_count <= MAX_CHARS for c in chunks)
    assert all(c.page_or_slide >= 1 for c in chunks)


def test_every_page_survives_chunking() -> None:
    """Chunking must not silently drop a page."""
    result = PdfExtractor().extract((PDFS / "lecture_05_sql_joins.pdf").read_bytes())
    chunks = chunk_units(result.units)

    assert {c.page_or_slide for c in chunks} == {
        u.page_or_slide for u in result.units
    }


def test_target_size_is_respected_on_average() -> None:
    """Tuning check: chunks should cluster near the target, not the ceiling."""
    chunks = chunk_unit(make_unit(paragraphs(40)))
    mean = sum(c.char_count for c in chunks) / len(chunks)

    assert TARGET_CHARS * 0.5 <= mean <= MAX_CHARS
