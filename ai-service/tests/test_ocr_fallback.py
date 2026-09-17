"""OCR fallback tests.

Use a fake provider rather than the real API: tests must not depend on
credentials, cost money, or fail when a network is unavailable.
"""

from pathlib import Path

import pytest

from app.core.enums import ProcessingState
from app.extraction.base import ExtractionError
from app.extraction.pdf import PdfExtractor
from app.providers.ocr import OcrPage, OcrResult, OcrUnavailable

PDFS = Path(__file__).parent / "fixtures" / "pdfs"


@pytest.fixture(scope="module", autouse=True)
def ensure_fixtures() -> None:
    if not (PDFS / "partial_scan.pdf").exists():
        from tests.fixtures.make_pdfs import main

        main()


def load(name: str) -> bytes:
    return (PDFS / name).read_bytes()


class FakeOcr:
    """Returns prepared text for named pages, and records what it was asked."""

    def __init__(self, pages: dict[int, tuple[str, float]], configured: bool = True):
        self._pages = pages
        self._configured = configured
        self.calls = 0

    @property
    def is_configured(self) -> bool:
        return self._configured

    def read(self, data: bytes) -> OcrResult:
        self.calls += 1
        return OcrResult(
            pages=[
                OcrPage(page_number=n, text=text, confidence=conf, word_count=10)
                for n, (text, conf) in self._pages.items()
            ],
            engine="fake",
        )


class BrokenOcr:
    @property
    def is_configured(self) -> bool:
        return True

    def read(self, data: bytes) -> OcrResult:
        raise OcrUnavailable("service unreachable")


# --- when OCR should and should not run -----------------------------------------


def test_clean_document_never_calls_ocr() -> None:
    """A PDF that reads locally must not incur an API call or a charge."""
    ocr = FakeOcr({})
    result = PdfExtractor(ocr=ocr).extract(load("lecture_05_sql_joins.pdf"))

    assert result.state is ProcessingState.READY
    assert ocr.calls == 0


def test_blank_document_never_calls_ocr() -> None:
    """There is nothing on a blank page to read, so sending it only costs money."""
    ocr = FakeOcr({1: ("recovered", 0.99)})

    with pytest.raises(ExtractionError) as exc:
        PdfExtractor(ocr=ocr).extract(load("blank_pages.pdf"))

    assert exc.value.code == "blank_document"
    assert ocr.calls == 0


def test_unconfigured_ocr_leaves_gaps_as_they_were() -> None:
    ocr = FakeOcr({2: ("recovered", 0.99)}, configured=False)
    result = PdfExtractor(ocr=ocr).extract(load("partial_scan.pdf"))

    assert result.state is ProcessingState.PARTIAL
    assert result.unreadable_pages == [2, 3]
    assert ocr.calls == 0


# --- recovery -------------------------------------------------------------------


def test_ocr_recovers_unreadable_pages() -> None:
    ocr = FakeOcr(
        {
            2: ("Text recovered from the second scanned page.", 0.97),
            3: ("Text recovered from the third scanned page.", 0.95),
        }
    )
    result = PdfExtractor(ocr=ocr).extract(load("partial_scan.pdf"))

    assert result.state is ProcessingState.READY
    assert result.unreadable_pages == []
    assert [u.page_or_slide for u in result.units] == [1, 2, 3, 4]


def test_recovered_pages_keep_their_page_numbers() -> None:
    """A recovered page must still cite correctly, or the citation is wrong."""
    ocr = FakeOcr({2: ("Second page content recovered here.", 0.97)})
    result = PdfExtractor(ocr=ocr).extract(load("partial_scan.pdf"))

    page_two = next(u for u in result.units if u.page_or_slide == 2)
    assert "Second page content" in page_two.text


def test_recovered_pages_are_in_order() -> None:
    ocr = FakeOcr(
        {2: ("Recovered second page text.", 0.9), 3: ("Recovered third page.", 0.9)}
    )
    result = PdfExtractor(ocr=ocr).extract(load("partial_scan.pdf"))

    pages = [u.page_or_slide for u in result.units]
    assert pages == sorted(pages)


def test_ocr_confidence_is_used_not_the_local_heuristic() -> None:
    """The heuristic cannot judge text it did not read."""
    ocr = FakeOcr({2: ("Recovered text of reasonable length here.", 0.61)})
    result = PdfExtractor(ocr=ocr).extract(load("partial_scan.pdf"))

    page_two = next(u for u in result.units if u.page_or_slide == 2)
    assert page_two.confidence == 0.61


def test_low_confidence_ocr_is_barred_from_assessment() -> None:
    """Badly read text must not back a graded question."""
    from uuid import uuid4

    from app.core.enums import MaterialType
    from app.documents.pipeline import to_chunks, to_source_units

    ocr = FakeOcr({2: ("Poorly recovered text from a bad scan.", 0.42)})
    result = PdfExtractor(ocr=ocr).extract(load("partial_scan.pdf"))

    units = to_source_units(result, uuid4(), uuid4())
    chunks = to_chunks(units)
    recovered = next(c for c in chunks if c.source.page_or_slide == 2)

    assert not recovered.is_assessment_safe()
    assert result.material_type is MaterialType.PDF


def test_recovered_text_is_marked_as_ocr() -> None:
    """Downstream must be able to tell authored text from machine-read text."""
    ocr = FakeOcr({2: ("Recovered text of reasonable length here.", 0.97)})
    result = PdfExtractor(ocr=ocr).extract(load("partial_scan.pdf"))

    page_two = next(u for u in result.units if u.page_or_slide == 2)
    page_one = next(u for u in result.units if u.page_or_slide == 1)

    assert page_two.metadata["from_ocr"] is True
    assert page_one.metadata["from_ocr"] is False


# --- honest failure -------------------------------------------------------------


def test_pages_ocr_cannot_read_stay_gaps() -> None:
    """A photograph is unreadable by OCR too; it must not be silently filled."""
    ocr = FakeOcr({2: ("Recovered second page text here.", 0.97)})
    result = PdfExtractor(ocr=ocr).extract(load("partial_scan.pdf"))

    assert result.state is ProcessingState.PARTIAL
    assert result.unreadable_pages == [3]


def test_ocr_returning_nothing_leaves_the_document_unchanged() -> None:
    ocr = FakeOcr({})
    result = PdfExtractor(ocr=ocr).extract(load("partial_scan.pdf"))

    assert result.unreadable_pages == [2, 3]


def test_ocr_outage_does_not_fail_a_partly_readable_document() -> None:
    """A service being down must not lose the pages that did extract."""
    result = PdfExtractor(ocr=BrokenOcr()).extract(load("partial_scan.pdf"))

    assert result.state is ProcessingState.PARTIAL
    assert len(result.units) == 2


def test_ocr_too_short_to_be_usable_is_not_accepted() -> None:
    """A few stray characters are noise, not a recovered page."""
    ocr = FakeOcr({2: ("x", 0.99)})
    result = PdfExtractor(ocr=ocr).extract(load("partial_scan.pdf"))

    assert result.unreadable_pages == [2, 3]
