"""PPTX extraction tests.

Run against real generated decks rather than mocks, because the behaviour that
matters is what python-pptx does with real files.
"""

from pathlib import Path

import pytest

from app.core.enums import MaterialType, ProcessingState
from app.extraction.base import ExtractionError
from app.extraction.pptx import PptxExtractor

DECKS = Path(__file__).parent / "fixtures" / "pptx"


@pytest.fixture(scope="module", autouse=True)
def ensure_fixtures() -> None:
    if not (DECKS / "week_05_slides.pptx").exists():
        from tests.fixtures.make_pptx import main

        main()


@pytest.fixture
def extractor() -> PptxExtractor:
    return PptxExtractor()


def load(name: str) -> bytes:
    return (DECKS / name).read_bytes()


# --- provenance ----------------------------------------------------------------


def test_every_unit_knows_its_slide(extractor: PptxExtractor) -> None:
    result = extractor.extract(load("week_05_slides.pptx"))

    assert [u.page_or_slide for u in result.units] == [1, 2, 3, 4, 5, 6]


def test_slide_numbers_are_one_indexed_and_correct(extractor: PptxExtractor) -> None:
    """The fourth slide must cite as slide 4, not 3."""
    result = extractor.extract(load("week_05_slides.pptx"))
    slide_four = next(u for u in result.units if u.page_or_slide == 4)

    assert "inner join" in slide_four.text.lower()
    # Unique to slide 4, so a wrong slide cannot pass by coincidence.
    assert "excluded entirely" in slide_four.text


def test_content_stays_on_its_own_slide(extractor: PptxExtractor) -> None:
    result = extractor.extract(load("week_05_slides.pptx"))
    slide_four = next(u for u in result.units if u.page_or_slide == 4)

    assert "optimiser" not in slide_four.text.lower()
    assert "null" not in slide_four.text.lower().split("[speaker notes]")[0]


def test_citation_label_says_slide_not_page() -> None:
    """A deck citation must read "slide 14", not "page 14"."""
    from uuid import uuid4

    from app.core.enums import ProvenanceType
    from app.core.schemas import SourceRef

    ref = SourceRef(
        material_uuid=uuid4(),
        material_type=MaterialType.PPTX,
        page_or_slide=14,
        provenance_type=ProvenanceType.LECTURER_SOURCE,
    )

    assert "slide 14" in ref.label()


# --- structure: the part PDFs do not have --------------------------------------


def test_slide_title_becomes_the_section(extractor: PptxExtractor) -> None:
    result = extractor.extract(load("week_05_slides.pptx"))
    sections = {u.page_or_slide: u.section for u in result.units}

    assert sections[4] == "Inner Join"
    assert sections[5] == "Left Outer Join"


def test_title_appears_before_body_text(extractor: PptxExtractor) -> None:
    result = extractor.extract(load("week_05_slides.pptx"))
    slide_four = next(u for u in result.units if u.page_or_slide == 4)

    assert slide_four.text.index("Inner Join") < slide_four.text.index("Returns only")


def test_shapes_are_read_top_to_bottom_not_file_order(
    extractor: PptxExtractor,
) -> None:
    """The deck stores these shapes bottom-first, as a term's editing produces.

    Without position-based sorting the text comes out reversed and every
    downstream summary inherits the scrambling.
    """
    result = extractor.extract(load("out_of_order.pptx"))
    text = result.units[0].text

    assert text.index("FIRST") < text.index("SECOND") < text.index("THIRD")


def test_speaker_notes_are_captured_and_labelled(extractor: PptxExtractor) -> None:
    """Lecturers often put the real explanation in the notes.

    Notes are kept, but marked, so generation can tell slide content from
    spoken commentary.
    """
    result = extractor.extract(load("week_05_slides.pptx"))
    slide_four = next(u for u in result.units if u.page_or_slide == 4)

    assert "[Speaker notes]" in slide_four.text
    assert "students expect NULLs" in slide_four.text
    assert slide_four.metadata["has_notes"] is True


def test_slides_without_notes_are_marked_as_such(extractor: PptxExtractor) -> None:
    result = extractor.extract(load("week_05_slides.pptx"))
    slide_one = next(u for u in result.units if u.page_or_slide == 1)

    assert slide_one.metadata["has_notes"] is False
    assert "[Speaker notes]" not in slide_one.text


def test_tables_keep_their_row_structure(extractor: PptxExtractor) -> None:
    """A comparison table must stay readable as text."""
    result = extractor.extract(load("with_table.pptx"))
    text = result.units[0].text

    assert "Inner | Only matching rows" in text
    assert "Left outer | All left rows, NULL padded" in text


# --- honest failure ------------------------------------------------------------


def test_image_only_slides_are_reported_as_gaps(extractor: PptxExtractor) -> None:
    """Diagram-only slides must be named, not silently skipped."""
    result = extractor.extract(load("partial_deck.pptx"))

    assert result.state is ProcessingState.PARTIAL
    assert result.unreadable_pages == [2, 3]
    assert [u.page_or_slide for u in result.units] == [1, 4]


def test_partial_deck_still_returns_readable_slides(
    extractor: PptxExtractor,
) -> None:
    result = extractor.extract(load("partial_deck.pptx"))

    assert len(result.units) == 2
    assert "Readable Opening" in result.units[0].text


def test_clean_deck_is_ready(extractor: PptxExtractor) -> None:
    result = extractor.extract(load("week_05_slides.pptx"))

    assert result.state is ProcessingState.READY
    assert result.unreadable_pages == []


def test_deck_with_no_text_anywhere_fails(extractor: PptxExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("image_only_deck.pptx"))

    assert exc.value.code == "no_readable_text"


def test_deck_with_no_slides_fails(extractor: PptxExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("no_slides.pptx"))

    assert exc.value.code == "empty_pptx"


def test_corrupt_deck_is_refused(extractor: PptxExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("corrupt.pptx"))

    assert exc.value.code in {"corrupt_pptx", "unreadable_pptx"}


def test_empty_bytes_are_refused(extractor: PptxExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(b"")

    assert exc.value.code == "empty_file"


# --- limits --------------------------------------------------------------------


def test_deck_past_the_slide_limit_is_refused(extractor: PptxExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("oversized_deck.pptx"))

    assert exc.value.code == "document_too_long"
    assert "301" in exc.value.detail


def test_slide_limit_is_checked_before_reading_slides(
    extractor: PptxExtractor,
) -> None:
    """Rejection must be cheap: no parsing every shape first."""
    import time

    start = time.perf_counter()
    with pytest.raises(ExtractionError):
        extractor.extract(load("oversized_deck.pptx"))

    assert time.perf_counter() - start < 2.0


# --- terseness -----------------------------------------------------------------


def test_short_slides_stay_assessment_safe(extractor: PptxExtractor) -> None:
    """Slides are meant to be sparse.

    A title plus one bullet is a legitimate, fully readable slide, and must not
    be penalised the way a near-empty PDF page would be.
    """
    result = extractor.extract(load("week_05_slides.pptx"))

    assert all(u.confidence >= 0.75 for u in result.units)


def test_extractor_supports_only_pptx(extractor: PptxExtractor) -> None:
    assert extractor.supports(MaterialType.PPTX)
    assert not extractor.supports(MaterialType.PDF)
    assert not extractor.supports(MaterialType.DOCX)


# --- designed decks ------------------------------------------------------------


def test_title_is_inferred_when_there_is_no_title_placeholder(
    extractor: PptxExtractor,
) -> None:
    """Found on a real pitch deck.

    Designed decks routinely put the title in a plain text box, so relying on
    the placeholder type alone left most slides with no section label at all.
    """
    result = extractor.extract(load("designed_deck.pptx"))
    sections = [u.section for u in result.units]

    assert "OUR MODEL CANVAS" in sections
    assert "KEY MARKETING CHANNELS" in sections
    assert None not in sections


def test_inferred_title_is_not_a_whole_sentence(extractor: PptxExtractor) -> None:
    """A paragraph must not become the section label."""
    from app.extraction.pptx import _infer_title

    assert _infer_title("A short title") == "A short title"
    assert _infer_title("This line ends like a sentence.") is None
    assert _infer_title("x" * 120) is None
