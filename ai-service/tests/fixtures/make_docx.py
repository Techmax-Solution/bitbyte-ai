"""Generate the DOCX fixtures the extraction tests run against.

Real documents rather than mocks. Run: python -m tests.fixtures.make_docx
"""

from __future__ import annotations

from pathlib import Path

from docx import Document

FIXTURES = Path(__file__).parent / "docx"


def make_lecture_notes() -> None:
    """Notes with a real heading hierarchy, a list and an interleaved table.

    The table sits between two headed sections deliberately: reading paragraphs
    and tables as separate collections would move it out of its section.
    """
    document = Document()
    document.add_heading("Database Systems: Joins", level=1)
    document.add_paragraph(
        "These notes cover how relations are combined in SQL."
    )

    document.add_heading("Inner Joins", level=2)
    document.add_paragraph(
        "An inner join returns only rows with a match in both relations. "
        "Rows without a counterpart are excluded entirely from the result."
    )
    document.add_paragraph("Matching rows only", style="List Bullet")
    document.add_paragraph("Unmatched rows disappear", style="List Bullet")

    table = document.add_table(rows=3, cols=2)
    rows = [
        ("Join type", "Rows returned"),
        ("Inner", "Only matching rows"),
        ("Left outer", "All left rows, NULL padded"),
    ]
    for r, (left, right) in enumerate(rows):
        table.cell(r, 0).text = left
        table.cell(r, 1).text = right

    document.add_heading("Left Outer Joins", level=2)
    document.add_paragraph(
        "A left outer join keeps every row from the left relation and pads "
        "missing right-hand values with NULL."
    )

    document.add_heading("Query Optimisation", level=1)
    document.add_paragraph(
        "The optimiser rewrites a join into a cheaper execution plan."
    )

    document.save(FIXTURES / "lecture_notes.docx")


def make_nested_headings() -> None:
    """Three heading levels, to check the heading path is built correctly."""
    document = Document()
    document.add_heading("Chapter One", level=1)
    document.add_paragraph("Chapter introduction text goes here for context.")
    document.add_heading("Section A", level=2)
    document.add_paragraph("Section A body text with enough length to count.")
    document.add_heading("Subsection i", level=3)
    document.add_paragraph("Subsection body text with enough length to count.")
    document.add_heading("Chapter Two", level=1)
    document.add_paragraph("A new chapter resets the heading path entirely.")
    document.save(FIXTURES / "nested_headings.docx")


def make_no_headings() -> None:
    """Flat prose with no headings at all: still extractable."""
    document = Document()
    for _ in range(3):
        document.add_paragraph(
            "This document has no headings whatsoever, only continuous prose "
            "that still needs to be extracted and cited somehow."
        )
    document.save(FIXTURES / "no_headings.docx")


def make_empty_section() -> None:
    """A heading that promises content the document does not deliver."""
    document = Document()
    document.add_heading("Populated Section", level=1)
    document.add_paragraph(
        "This section has real content beneath its heading, unlike the next."
    )
    document.add_heading("Empty Section", level=1)
    document.add_heading("Another Populated Section", level=1)
    document.add_paragraph(
        "This section also has real content beneath its own heading."
    )
    document.save(FIXTURES / "empty_section.docx")


def make_parent_headings() -> None:
    """A heading whose content lives entirely in its subheadings.

    Standard academic structure: METHODOLOGY goes straight to its subsections.
    That is not missing content and must not be reported as a gap. The trailing
    heading with nothing under it anywhere is a real gap and must be.
    """
    document = Document()
    document.add_heading("METHODOLOGY", level=1)
    document.add_heading("Data Collection", level=2)
    document.add_paragraph(
        "Reviews were scraped from vendor APIs over a two-week window."
    )
    document.add_heading("Data Preprocessing", level=2)
    document.add_paragraph(
        "Text was lowercased, tokenised and stripped of stop words."
    )
    document.add_heading("APPENDIX", level=1)
    document.save(FIXTURES / "parent_headings.docx")


def make_long_section() -> None:
    """One section past the split threshold."""
    document = Document()
    document.add_heading("Very Long Section", level=1)
    for number in range(80):
        document.add_paragraph(
            f"Paragraph {number} of a deliberately long section that must be "
            "split so that a single citation never covers an entire chapter."
        )
    document.save(FIXTURES / "long_section.docx")


def make_blank() -> None:
    """A valid document containing nothing."""
    Document().save(FIXTURES / "blank.docx")


def make_corrupt() -> None:
    """Bytes that are not a DOCX package."""
    (FIXTURES / "corrupt.docx").write_bytes(b"PK\x03\x04 not a real docx at all")


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    make_lecture_notes()
    make_nested_headings()
    make_no_headings()
    make_empty_section()
    make_parent_headings()
    make_long_section()
    make_blank()
    make_corrupt()
    for path in sorted(FIXTURES.glob("*.docx")):
        print(f"{path.name:26} {path.stat().st_size:>8} bytes")


if __name__ == "__main__":
    main()
