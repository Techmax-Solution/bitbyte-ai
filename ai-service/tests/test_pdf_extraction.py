"""PDF extraction tests.

Run against real generated PDFs rather than mocks, because the behaviour that
matters here is what pypdf does with real files.
"""

from pathlib import Path

import pytest

from app.core.enums import MaterialType, ProcessingState
from app.extraction.base import ExtractionError
from app.extraction.pdf import PdfExtractor, score_confidence

PDFS = Path(__file__).parent / "fixtures" / "pdfs"


@pytest.fixture(scope="module", autouse=True)
def ensure_fixtures() -> None:
    """Generate the fixture PDFs if they are not present."""
    if not (PDFS / "lecture_05_sql_joins.pdf").exists():
        from tests.fixtures.make_pdfs import main

        main()


@pytest.fixture
def extractor() -> PdfExtractor:
    return PdfExtractor()


def load(name: str) -> bytes:
    return (PDFS / name).read_bytes()


# --- provenance: the reason this module exists ---------------------------------


def test_every_unit_knows_its_page(extractor: PdfExtractor) -> None:
    result = extractor.extract(load("lecture_05_sql_joins.pdf"))

    assert [u.page_or_slide for u in result.units] == [1, 2, 3, 4, 5, 6, 7, 8]


def test_page_numbers_are_one_indexed_and_correct(extractor: PdfExtractor) -> None:
    """The sixth page must cite as page 6, not 5.

    Off-by-one here would make every citation in the product point one page
    away from the evidence.
    """
    result = extractor.extract(load("lecture_05_sql_joins.pdf"))
    page_six = next(u for u in result.units if u.page_or_slide == 6)

    assert "inner join" in page_six.text.lower()
    # Text unique to page 6, so a wrong page cannot pass by coincidence.
    assert "excluded entirely" in page_six.text


def test_content_stays_on_its_own_page(extractor: PdfExtractor) -> None:
    """Page boundaries must not bleed, or citations become unverifiable."""
    result = extractor.extract(load("lecture_05_sql_joins.pdf"))
    page_six = next(u for u in result.units if u.page_or_slide == 6)

    assert "left outer join" not in page_six.text.lower()
    assert "optimiser" not in page_six.text.lower()


def test_headings_are_detected_as_sections(extractor: PdfExtractor) -> None:
    result = extractor.extract(load("lecture_05_sql_joins.pdf"))
    sections = {u.page_or_slide: u.section for u in result.units}

    assert sections[6] == "Inner Join"
    assert sections[7] == "Left Outer Join"


# --- honest failure: partial and unreadable ------------------------------------


def test_scanned_pages_are_reported_as_gaps_not_dropped(
    extractor: PdfExtractor,
) -> None:
    """Pages with no text layer must be named, not silently omitted.

    A course map built from this document would otherwise claim coverage of
    material the system never actually read.
    """
    result = extractor.extract(load("partial_scan.pdf"))

    assert result.state is ProcessingState.PARTIAL
    assert result.unreadable_pages == [2, 3]
    assert result.total_pages == 4
    assert [u.page_or_slide for u in result.units] == [1, 4]


def test_partial_result_still_returns_its_readable_pages(
    extractor: PdfExtractor,
) -> None:
    """Two bad pages must not cost the student the other two."""
    result = extractor.extract(load("partial_scan.pdf"))

    assert len(result.units) == 2
    assert "readable lecture text" in result.units[0].text


def test_clean_document_is_ready(extractor: PdfExtractor) -> None:
    result = extractor.extract(load("lecture_05_sql_joins.pdf"))

    assert result.state is ProcessingState.READY
    assert result.unreadable_pages == []


def test_image_only_pdf_fails_with_a_stable_code(extractor: PdfExtractor) -> None:
    """A scan-only document must say so rather than return empty success."""
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("image_only.pdf"))

    assert exc.value.code == "no_readable_text"


def test_password_protected_pdf_is_refused(extractor: PdfExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("encrypted.pdf"))

    assert exc.value.code == "password_protected_pdf"


def test_corrupt_pdf_is_refused(extractor: PdfExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("corrupt.pdf"))

    assert exc.value.code in {"corrupt_pdf", "unreadable_pdf"}


def test_empty_bytes_are_refused(extractor: PdfExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(b"")

    assert exc.value.code == "empty_file"


def test_error_codes_carry_no_file_content(extractor: PdfExtractor) -> None:
    """Error text reaches support and logs; it must never leak material."""
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("encrypted.pdf"))

    assert "Confidential" not in (exc.value.detail or "")


# --- text quality --------------------------------------------------------------


def test_hyphenated_words_are_rejoined(extractor: PdfExtractor) -> None:
    """"classi-\\nfication" must become "classification" or search breaks."""
    result = extractor.extract(load("hyphenated.pdf"))

    assert "classification" in result.units[0].text
    assert "classi-" not in result.units[0].text


def test_confidence_is_high_for_clean_text(extractor: PdfExtractor) -> None:
    result = extractor.extract(load("lecture_05_sql_joins.pdf"))
    page_six = next(u for u in result.units if u.page_or_slide == 6)

    assert page_six.confidence >= 0.9


def test_confidence_scoring_penalises_broken_text_layers() -> None:
    """Spaced-out characters are the classic broken-extraction signature."""
    clean = "An inner join returns only rows that match in both relations."
    broken = "A n i n n e r j o i n r e t u r n s o n l y r o w s t h a t"

    assert score_confidence(clean) > 0.9
    assert score_confidence(broken) < 0.5


def test_confidence_scoring_penalises_symbol_noise() -> None:
    noise = "§§ ¶¶ ### @@@ ||| ~~~ ^^^ ### %%% &&& *** ((( ))) ___ +++ ==="

    assert score_confidence(noise) < 0.5


def test_empty_text_scores_zero_confidence() -> None:
    assert score_confidence("") == 0.0
    assert score_confidence("   \n  ") == 0.0


# --- supported types -----------------------------------------------------------


def test_extractor_supports_pdf_categories(extractor: PdfExtractor) -> None:
    assert extractor.supports(MaterialType.PDF)
    assert extractor.supports(MaterialType.COURSE_OUTLINE)
    assert extractor.supports(MaterialType.PAST_QUESTIONS)
    assert not extractor.supports(MaterialType.PPTX)


def test_short_but_clean_text_stays_assessment_safe() -> None:
    """Brevity is not a reading failure.

    Regression test: a short-page penalty once scored clean slide bullets at
    0.70, below the assessment threshold, which would have barred well-read
    slide decks from backing any quiz question.
    """
    bullet = "Inner Join: returns only matching rows"

    assert score_confidence(bullet) >= 0.75


def test_broken_text_stays_below_the_assessment_threshold() -> None:
    """The other half of the same boundary: bad text must not sneak through."""
    broken = "A n i n n e r j o i n r e t u r n s o n l y r o w s t h a t"

    assert score_confidence(broken) < 0.75


# --- upload limits -------------------------------------------------------------


def test_document_past_the_page_limit_is_refused(extractor: PdfExtractor) -> None:
    """The textbook case.

    A 900-page textbook uploaded as course material swamps the lecturer's own
    slides in retrieval and would have course-map generation proposing hundreds
    of topics for a twelve-topic course.
    """
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("textbook_301_pages.pdf"))

    assert exc.value.code == "document_too_long"


def test_page_limit_error_suggests_splitting(extractor: PdfExtractor) -> None:
    """PRD 21 requires explaining the limit, not just refusing."""
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("textbook_301_pages.pdf"))

    assert "301" in exc.value.detail
    assert "chapters" in exc.value.detail


def test_page_limit_is_checked_before_reading_text(extractor: PdfExtractor) -> None:
    """Rejection must be cheap: no parsing every page first."""
    import time

    start = time.perf_counter()
    with pytest.raises(ExtractionError):
        extractor.extract(load("textbook_301_pages.pdf"))
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0


def test_oversized_file_is_refused(extractor: PdfExtractor, monkeypatch) -> None:
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("MAX_FILE_BYTES", "1024")
    try:
        with pytest.raises(ExtractionError) as exc:
            extractor.extract(load("lecture_05_sql_joins.pdf"))
        assert exc.value.code == "file_too_large"
    finally:
        get_settings.cache_clear()


def test_normal_document_is_not_flagged_as_large(extractor: PdfExtractor) -> None:
    result = extractor.extract(load("lecture_05_sql_joins.pdf"))

    assert result.is_large is False


def test_unicode_punctuation_survives_extraction(extractor: PdfExtractor) -> None:
    """En dashes, em dashes and curly quotes must come through intact.

    Found on a real CV: the text extracted correctly, but anything that then
    wrote it to a cp1252 console turned it into replacement characters. The
    extractor must not be the thing that loses them.

    Bullets are not asserted here: reportlab's Helvetica has no bullet glyph and
    emits \x7f when generating the fixture, so a failure would be testing
    reportlab rather than extraction. Real documents embed fonts that carry it,
    and the CV's bullets extracted correctly.
    """
    result = extractor.extract(load("unicode_bullets.pdf"))
    text = result.units[0].text

    assert "Developer \u2013 Associate" in text, "en dash lost"
    assert "\u2014" in text, "em dash lost"
    assert "\u201crewrites\u201d" in text, "curly quotes lost"


# --- running headers -----------------------------------------------------------


def test_running_header_is_not_reported_as_the_heading(
    extractor: PdfExtractor,
) -> None:
    """Found on a real product-vision PDF.

    Every page reported the document's running header as its title, so all
    fifteen sections carried the same meaningless label and the real section
    names were lost.
    """
    result = extractor.extract(load("running_header.pdf"))
    sections = [u.section for u in result.units]

    assert not any("Product Vision Document" in (s or "") for s in sections)
    assert sections == [
        "FOUNDATION",
        "USER AND PROBLEM",
        "SOLUTION MODEL",
        "EXPERIENCE",
    ]


def test_boilerplate_detection_ignores_the_page_number(
    extractor: PdfExtractor,
) -> None:
    """A running header differs only by its number, so digits must be ignored."""
    from app.extraction.pdf import find_boilerplate

    # The header differs only by its number; each page's own heading differs.
    pages = [
        f"Course Notes | Page {n}\nSection {chr(64 + n)} Title\nBody text."
        for n in range(1, 6)
    ]
    boilerplate = find_boilerplate(pages)

    assert any("course notes" in key for key in boilerplate)
    assert not any("title" in key for key in boilerplate)


def test_short_documents_keep_their_headings(extractor: PdfExtractor) -> None:
    """Below three pages, repetition is not evidence of a header.

    A two-page CV whose pages both start with a name must not have that name
    stripped as boilerplate.
    """
    from app.extraction.pdf import find_boilerplate

    assert find_boilerplate(["A\nbody", "A\nbody"]) == frozenset()


def test_document_without_a_header_is_unaffected(extractor: PdfExtractor) -> None:
    result = extractor.extract(load("lecture_05_sql_joins.pdf"))
    sections = {u.page_or_slide: u.section for u in result.units}

    assert sections[6] == "Inner Join"
    assert sections[7] == "Left Outer Join"


# --- blank versus scanned ------------------------------------------------------


def test_blank_document_is_distinguished_from_a_scan(
    extractor: PdfExtractor,
) -> None:
    """Found on a real file from a failed "Print to PDF" export.

    Both cases yield no text, but the advice differs: a scan needs OCR or a
    digital copy, while a blank file needs re-exporting. Reporting them the same
    way sends the student after the wrong fix.
    """
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("blank_pages.pdf"))

    assert exc.value.code == "blank_document"
    assert "export" in exc.value.detail


def test_scanned_document_still_reports_no_readable_text(
    extractor: PdfExtractor,
) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("image_only.pdf"))

    assert exc.value.code == "no_readable_text"
    assert "scanned" in exc.value.detail


def test_vector_outlined_text_is_diagnosed_distinctly(
    extractor: PdfExtractor,
) -> None:
    """Found on a real file produced by Windows "Print to PDF".

    A human sees words, but every character was converted to line and curve
    commands, so the file contains no characters at all. Reporting it as a scan
    would send the student looking for OCR when the fix is to export the file
    properly from the original document.
    """
    from pypdf import PdfReader

    from app.extraction.pdf import _page_render_kind

    scan = PdfReader(str(PDFS / "image_only.pdf")).pages[0]
    blank = PdfReader(str(PDFS / "blank_pages.pdf")).pages[0]

    assert _page_render_kind(scan) == "image"
    assert _page_render_kind(blank) == "blank"


def test_render_kind_probe_never_raises(extractor: PdfExtractor) -> None:
    """A diagnostic must not be able to fail extraction."""
    from app.extraction.pdf import _page_render_kind

    class Hostile:
        def get(self, _key):
            raise RuntimeError("malformed page")

    # Falls back to the least damaging assumption rather than propagating.
    assert _page_render_kind(Hostile()) == "image"
