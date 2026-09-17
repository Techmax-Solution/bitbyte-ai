"""Gap reporting tests.

The PRD requires identifying which parts of a material could not be read, not
just that something failed. A student told "slide 10 contains only images" can
replace it; a student told "processing incomplete" has nothing to act on.
"""

from pathlib import Path

import pytest

from app.extraction.docx import DocxExtractor
from app.extraction.pdf import PdfExtractor
from app.extraction.pptx import PptxExtractor

PDFS = Path(__file__).parent / "fixtures" / "pdfs"
DECKS = Path(__file__).parent / "fixtures" / "pptx"
DOCS = Path(__file__).parent / "fixtures" / "docx"


@pytest.fixture(scope="module", autouse=True)
def ensure_fixtures() -> None:
    for marker, module in [
        (PDFS / "partial_scan.pdf", "make_pdfs"),
        (DECKS / "partial_deck.pptx", "make_pptx"),
        (DOCS / "empty_section.docx", "make_docx"),
    ]:
        if not marker.exists():
            __import__(f"tests.fixtures.{module}", fromlist=["main"]).main()


def test_pdf_gap_says_the_page_and_the_reason() -> None:
    result = PdfExtractor().extract((PDFS / "partial_scan.pdf").read_bytes())
    gaps = result.describe_gaps()

    assert len(gaps) == 2
    assert "page 2" in gaps[0]
    assert "scan" in gaps[0]


def test_pptx_gap_distinguishes_images_from_empty_slides() -> None:
    """An image-only slide needs replacing; an empty one is a layout artefact."""
    result = PptxExtractor().extract((DECKS / "partial_deck.pptx").read_bytes())
    gaps = result.describe_gaps()

    assert len(gaps) == 2
    assert all("slide" in gap for gap in gaps)


def test_docx_gap_names_the_heading_not_a_number() -> None:
    """A Word file has no pages, so a number tells the student nothing."""
    result = DocxExtractor().extract((DOCS / "empty_section.docx").read_bytes())
    gaps = result.describe_gaps()

    assert gaps == ['"Empty Section": the heading has no content beneath it']


def test_clean_documents_report_no_gaps() -> None:
    result = PdfExtractor().extract((PDFS / "lecture_05_sql_joins.pdf").read_bytes())

    assert result.describe_gaps() == []


def test_every_gap_has_a_reason() -> None:
    """No gap may be reported without saying why."""
    result = PptxExtractor().extract((DECKS / "partial_deck.pptx").read_bytes())

    assert set(result.gap_reasons) == set(result.unreadable_pages)
    assert all(reason for reason in result.gap_reasons.values())


def test_gap_descriptions_reach_the_job_result() -> None:
    """Laravel renders these, so they must survive the pipeline summary."""
    from uuid import uuid4

    from app.core.enums import MaterialType
    from app.documents.pipeline import process_and_describe, summarise

    _, document, result = process_and_describe(
        data=(PDFS / "partial_scan.pdf").read_bytes(),
        material_type=MaterialType.PDF,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )
    summary = summarise(document, result)

    assert len(summary["gap_descriptions"]) == 2
    assert "page 2" in summary["gap_descriptions"][0]
