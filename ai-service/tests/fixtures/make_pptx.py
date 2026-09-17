"""Generate the PPTX fixtures the extraction tests run against.

Real decks rather than mocks. Run: python -m tests.fixtures.make_pptx
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt

FIXTURES = Path(__file__).parent / "pptx"

TITLE_AND_BODY = 1
TITLE_ONLY = 5
BLANK = 6

# Slide 4 is the one the citation tests assert on: text unique to that slide, so
# a wrong slide number cannot pass by coincidence.
WEEK_05_SLIDES = [
    ("Database Systems: Week 5", "Joins and query composition."),
    ("Relational Recap", "A relation is a set of tuples over an attribute schema."),
    ("Why Join?", "Data is split across relations to avoid redundancy."),
    (
        "Inner Join",
        "Returns only rows with a match in both relations.\n"
        "Rows without a counterpart are excluded entirely.",
    ),
    ("Left Outer Join", "Keeps every left row and pads missing values with NULL."),
    ("Query Optimisation", "The optimiser rewrites a join into a cheaper plan."),
]


def _add(presentation, layout_index: int, title: str, body: str = "") -> object:
    slide = presentation.slides.add_slide(presentation.slide_layouts[layout_index])
    if slide.shapes.title is not None:
        slide.shapes.title.text = title
    if body and len(slide.placeholders) > 1:
        slide.placeholders[1].text = body
    return slide


def make_lecture_deck() -> None:
    """A clean deck with titles, bodies and one set of speaker notes."""
    presentation = Presentation()
    for title, body in WEEK_05_SLIDES:
        slide = _add(presentation, TITLE_AND_BODY, title, body)
        if title == "Inner Join":
            slide.notes_slide.notes_text_frame.text = (
                "Stress that unmatched rows disappear; students expect NULLs here."
            )
    presentation.save(FIXTURES / "week_05_slides.pptx")


def make_out_of_order_deck() -> None:
    """Shapes added bottom-first, as happens when a deck is edited over a term.

    The file stores shapes in creation order. A reader sees them top to bottom.
    Extraction must follow the reader, not the file.
    """
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[BLANK])

    # Deliberately added bottom, then middle, then top.
    for top_inches, text in [
        (5.0, "THIRD: and finally the conclusion."),
        (3.0, "SECOND: then the middle point."),
        (1.0, "FIRST: this appears at the top of the slide."),
    ]:
        box = slide.shapes.add_textbox(
            Inches(1), Inches(top_inches), Inches(7), Inches(1)
        )
        box.text_frame.text = text
        box.text_frame.paragraphs[0].runs[0].font.size = Pt(18)

    presentation.save(FIXTURES / "out_of_order.pptx")


def make_designed_deck() -> None:
    """A deck built the way real designed decks are.

    The title sits in a plain text box rather than a title placeholder, and
    every slide carries a slide-number placeholder. Both are common in decks
    made from a template, and both defeat naive extraction: the title goes
    undetected and the page number is pulled in as though it were content.
    """
    presentation = Presentation()
    for number, (title, body) in enumerate(
        [
            ("OUR MODEL CANVAS", "Revenue, costs and channels."),
            ("KEY MARKETING CHANNELS", "Social media and partnerships."),
            ("TEAM NAMES", "Stella, Theophilus and Henrietha."),
        ],
        start=1,
    ):
        slide = presentation.slides.add_slide(presentation.slide_layouts[BLANK])

        box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(7), Inches(1))
        box.text_frame.text = title + "\n" + body

        # Slide-number placeholders are added via the layout in real decks; a
        # text box at the footer position stands in for one here.
        number_box = slide.shapes.add_textbox(
            Inches(8), Inches(6.5), Inches(1), Inches(0.4)
        )
        number_box.text_frame.text = str(number)

    presentation.save(FIXTURES / "designed_deck.pptx")


def make_table_deck() -> None:
    """A slide whose content is a comparison table."""
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[TITLE_ONLY])
    slide.shapes.title.text = "Join Types Compared"

    table = slide.shapes.add_table(
        3, 2, Inches(1), Inches(2), Inches(7), Inches(2)
    ).table
    rows = [
        ("Join type", "Rows returned"),
        ("Inner", "Only matching rows"),
        ("Left outer", "All left rows, NULL padded"),
    ]
    for r, (left, right) in enumerate(rows):
        table.cell(r, 0).text = left
        table.cell(r, 1).text = right

    presentation.save(FIXTURES / "with_table.pptx")


def make_partial_deck() -> None:
    """Readable slides either side of image-only slides.

    The empty slides stand in for the diagram-only slides every real deck has.
    They must be reported as gaps, not silently skipped.
    """
    presentation = Presentation()
    _add(presentation, TITLE_AND_BODY, "Readable Opening", "This slide has content.")
    presentation.slides.add_slide(presentation.slide_layouts[BLANK])
    presentation.slides.add_slide(presentation.slide_layouts[BLANK])
    _add(presentation, TITLE_AND_BODY, "Readable Close", "This slide also has content.")
    presentation.save(FIXTURES / "partial_deck.pptx")


def make_empty_deck() -> None:
    """A deck of blank slides: nothing recoverable anywhere."""
    presentation = Presentation()
    for _ in range(3):
        presentation.slides.add_slide(presentation.slide_layouts[BLANK])
    presentation.save(FIXTURES / "image_only_deck.pptx")


def make_no_slides() -> None:
    """A valid PPTX package containing no slides at all."""
    Presentation().save(FIXTURES / "no_slides.pptx")


def make_corrupt() -> None:
    """Bytes that are not a PPTX package."""
    (FIXTURES / "corrupt.pptx").write_bytes(b"PK\x03\x04 this is not a real pptx")


def make_oversized_deck() -> None:
    """A deck past the slide limit."""
    presentation = Presentation()
    for number in range(1, 302):
        _add(presentation, TITLE_ONLY, f"Slide {number} of 301")
    presentation.save(FIXTURES / "oversized_deck.pptx")


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    make_lecture_deck()
    make_out_of_order_deck()
    make_designed_deck()
    make_table_deck()
    make_partial_deck()
    make_empty_deck()
    make_no_slides()
    make_corrupt()
    make_oversized_deck()
    for path in sorted(FIXTURES.glob("*.pptx")):
        print(f"{path.name:28} {path.stat().st_size:>8} bytes")


if __name__ == "__main__":
    main()
