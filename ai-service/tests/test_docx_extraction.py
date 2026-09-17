"""DOCX extraction tests.

Run against real generated documents rather than mocks.
"""

from pathlib import Path

import pytest

from app.core.enums import MaterialType, ProcessingState
from app.extraction.base import ExtractionError
from app.extraction.docx import MAX_SECTION_CHARS, DocxExtractor

DOCS = Path(__file__).parent / "fixtures" / "docx"


@pytest.fixture(scope="module", autouse=True)
def ensure_fixtures() -> None:
    if not (DOCS / "lecture_notes.docx").exists():
        from tests.fixtures.make_docx import main

        main()


@pytest.fixture
def extractor() -> DocxExtractor:
    return DocxExtractor()


def load(name: str) -> bytes:
    return (DOCS / name).read_bytes()


# --- structure: headings replace page numbers ----------------------------------


def test_headings_become_the_citation_path(extractor: DocxExtractor) -> None:
    """A Word file has no pages, so the heading path is the citation.

    It is also more stable than a page number: reformatting the document does
    not move it.
    """
    result = extractor.extract(load("nested_headings.docx"))
    sections = [u.section for u in result.units]

    assert sections == [
        "Chapter One",
        "Chapter One > Section A",
        "Chapter One > Section A > Subsection i",
        "Chapter Two",
    ]


def test_heading_path_resets_at_a_new_top_level(extractor: DocxExtractor) -> None:
    """Chapter Two must not inherit Chapter One's subsections."""
    result = extractor.extract(load("nested_headings.docx"))
    last = result.units[-1]

    assert last.section == "Chapter Two"
    assert "Section A" not in last.section


def test_each_section_gets_a_sequential_number(extractor: DocxExtractor) -> None:
    result = extractor.extract(load("lecture_notes.docx"))

    assert [u.page_or_slide for u in result.units] == [1, 2, 3, 4]


def test_heading_depth_is_recorded(extractor: DocxExtractor) -> None:
    result = extractor.extract(load("nested_headings.docx"))

    assert result.units[0].metadata["heading_depth"] == 1
    assert result.units[2].metadata["heading_depth"] == 3


# --- the interleaving bug ------------------------------------------------------


def test_tables_stay_inside_their_own_section(extractor: DocxExtractor) -> None:
    """Paragraphs and tables are separate collections in python-docx.

    Reading them in turn rather than in document order drops every table out of
    the section it belongs to, so this walks the body elements instead.
    """
    result = extractor.extract(load("lecture_notes.docx"))
    inner = next(u for u in result.units if u.section.endswith("Inner Joins"))
    outer = next(u for u in result.units if u.section.endswith("Left Outer Joins"))

    assert "Inner | Only matching rows" in inner.text
    assert "Inner | Only matching rows" not in outer.text


def test_table_rows_keep_their_grouping(extractor: DocxExtractor) -> None:
    result = extractor.extract(load("lecture_notes.docx"))
    inner = next(u for u in result.units if u.section.endswith("Inner Joins"))

    assert "Left outer | All left rows, NULL padded" in inner.text


def test_list_items_are_marked(extractor: DocxExtractor) -> None:
    result = extractor.extract(load("lecture_notes.docx"))
    inner = next(u for u in result.units if u.section.endswith("Inner Joins"))

    assert "- Matching rows only" in inner.text


def test_body_text_stays_with_its_heading(extractor: DocxExtractor) -> None:
    result = extractor.extract(load("lecture_notes.docx"))
    inner = next(u for u in result.units if u.section.endswith("Inner Joins"))

    assert "excluded entirely" in inner.text
    assert "optimiser" not in inner.text.lower()


# --- documents without structure -----------------------------------------------


def test_document_without_headings_still_extracts(extractor: DocxExtractor) -> None:
    """Student notes are often flat prose with no headings at all."""
    result = extractor.extract(load("no_headings.docx"))

    assert result.state is ProcessingState.READY
    assert len(result.units) == 1
    assert result.units[0].section is None
    assert "continuous prose" in result.units[0].text


# --- honest failure ------------------------------------------------------------


def test_empty_section_is_reported_as_a_gap(extractor: DocxExtractor) -> None:
    """A heading with nothing under it promises content that is not there."""
    result = extractor.extract(load("empty_section.docx"))

    assert result.state is ProcessingState.PARTIAL
    assert result.unreadable_pages == [2]
    assert len(result.units) == 2


def test_blank_document_fails(extractor: DocxExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("blank.docx"))

    assert exc.value.code == "no_readable_text"


def test_corrupt_document_is_refused(extractor: DocxExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(load("corrupt.docx"))

    assert exc.value.code in {"corrupt_docx", "unreadable_docx"}


def test_empty_bytes_are_refused(extractor: DocxExtractor) -> None:
    with pytest.raises(ExtractionError) as exc:
        extractor.extract(b"")

    assert exc.value.code == "empty_file"


# --- long sections -------------------------------------------------------------


def test_long_section_is_split(extractor: DocxExtractor) -> None:
    """One citation must not cover an entire chapter."""
    result = extractor.extract(load("long_section.docx"))

    assert len(result.units) > 1
    assert all(len(u.text) <= MAX_SECTION_CHARS + 200 for u in result.units)


def test_split_parts_keep_the_same_heading(extractor: DocxExtractor) -> None:
    result = extractor.extract(load("long_section.docx"))

    assert all(u.section == "Very Long Section" for u in result.units)


def test_split_happens_on_paragraph_boundaries(extractor: DocxExtractor) -> None:
    """A citation should not start halfway through a sentence."""
    result = extractor.extract(load("long_section.docx"))

    for unit in result.units[1:]:
        assert unit.text.startswith("Paragraph ")


# --- supported types -----------------------------------------------------------


def test_extractor_supports_only_docx(extractor: DocxExtractor) -> None:
    assert extractor.supports(MaterialType.DOCX)
    assert not extractor.supports(MaterialType.PDF)
    assert not extractor.supports(MaterialType.PPTX)


def test_parent_heading_with_subsections_is_not_a_gap(
    extractor: DocxExtractor,
) -> None:
    """A heading whose content is in its subheadings is structure, not a gap.

    Found on a real dissertation: "METHODOLOGY" going straight to its own
    subsections was reported as unreadable, telling the student their material
    had failed to process when every word of it had been read.
    """
    result = extractor.extract(load("parent_headings.docx"))

    assert "METHODOLOGY" not in result.unreadable_labels
    assert any("Data Collection" in (u.section or "") for u in result.units)


def test_trailing_empty_heading_is_still_a_gap(extractor: DocxExtractor) -> None:
    """The other half: a heading with nothing under it anywhere is real."""
    result = extractor.extract(load("parent_headings.docx"))

    assert result.unreadable_labels == ["APPENDIX"]
    assert result.state is ProcessingState.PARTIAL


def test_gaps_are_named_not_numbered(extractor: DocxExtractor) -> None:
    """A Word file has no pages, so "section 8" tells the student nothing."""
    result = extractor.extract(load("empty_section.docx"))

    assert result.unreadable_labels == ["Empty Section"]
