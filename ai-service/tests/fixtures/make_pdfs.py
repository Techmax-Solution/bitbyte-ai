"""Generate the PDF fixtures the extraction tests run against.

Real PDFs rather than mocks, because the failures that matter here are the ones
pypdf produces on real files. Run: python -m tests.fixtures.make_pdfs
"""

from __future__ import annotations

import io
from pathlib import Path

from pypdf import PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

FIXTURES = Path(__file__).parent / "pdfs"

# Page 6 is the one the citation tests assert on: text that appears nowhere else
# in the document, so a wrong page number cannot accidentally pass.
LECTURE_PAGES = [
    ("Database Systems", "Course introduction and module overview."),
    ("Relational Model", "A relation is a set of tuples sharing an attribute schema."),
    ("Keys and Constraints", "A primary key uniquely identifies each tuple."),
    ("Relational Algebra", "Selection, projection and Cartesian product."),
    ("Introduction to Joins", "Joins combine tuples from two relations."),
    (
        "Inner Join",
        "An inner join returns only rows with a match in both relations. "
        "Rows without a counterpart are excluded entirely from the result.",
    ),
    (
        "Left Outer Join",
        "A left outer join keeps every row from the left relation and pads "
        "missing right-hand values with NULL.",
    ),
    ("Query Optimisation", "The optimiser rewrites a query into a cheaper plan."),
]


def _write_text_pdf(path: Path, pages: list[tuple[str, str]]) -> None:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    for heading, body in pages:
        pdf.setFont("Helvetica-Bold", 16)
        pdf.drawString(72, height - 96, heading)
        pdf.setFont("Helvetica", 11)
        text_object = pdf.beginText(72, height - 130)
        for line in _wrap(body, 78):
            text_object.textLine(line)
        pdf.drawText(text_object)
        pdf.showPage()

    pdf.save()
    path.write_bytes(buffer.getvalue())


def _wrap(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def make_lecture() -> None:
    """A clean, fully readable lecture PDF."""
    _write_text_pdf(FIXTURES / "lecture_05_sql_joins.pdf", LECTURE_PAGES)


def make_partial() -> None:
    """Readable pages either side of pages that carry no text layer.

    This is the scanned-page case: the document opens fine, but pages 2 and 3
    have nothing extractable. The extractor must report them as gaps rather
    than pretending the document is complete.
    """
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    _, height = A4

    pdf.setFont("Helvetica", 12)
    pdf.drawString(72, height - 96, "Page one is ordinary readable lecture text.")
    pdf.showPage()

    # Two pages with only a drawn rectangle: visually present, textually empty,
    # exactly like a scan.
    for _ in range(2):
        pdf.rect(72, height - 300, 400, 200, stroke=1, fill=0)
        pdf.showPage()

    pdf.setFont("Helvetica", 12)
    pdf.drawString(72, height - 96, "Page four is readable again after the scans.")
    pdf.showPage()

    pdf.save()
    (FIXTURES / "partial_scan.pdf").write_bytes(buffer.getvalue())


def make_image_only() -> None:
    """Every page lacks a text layer: nothing can be recovered at all."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    _, height = A4
    for _ in range(3):
        pdf.rect(72, height - 300, 400, 200, stroke=1, fill=0)
        pdf.showPage()
    pdf.save()
    (FIXTURES / "image_only.pdf").write_bytes(buffer.getvalue())


def make_encrypted() -> None:
    """A password-protected PDF, which must be refused rather than guessed at."""
    source = io.BytesIO()
    pdf = canvas.Canvas(source, pagesize=A4)
    pdf.drawString(72, 700, "Confidential lecture notes.")
    pdf.showPage()
    pdf.save()

    writer = PdfWriter(clone_from=io.BytesIO(source.getvalue()))
    writer.encrypt("a-real-user-password")
    out = io.BytesIO()
    writer.write(out)
    (FIXTURES / "encrypted.pdf").write_bytes(out.getvalue())


def make_corrupt() -> None:
    """Bytes that claim to be a PDF but are not."""
    (FIXTURES / "corrupt.pdf").write_bytes(b"%PDF-1.4\nthis is not a real pdf body")


def make_hyphenated() -> None:
    """Text hyphenated across a line break, which must be rejoined."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    _, height = A4
    text_object = pdf.beginText(72, height - 96)
    text_object.textLine("Normalisation reduces redundancy through classi-")
    text_object.textLine("fication of functional dependencies in a schema.")
    pdf.drawText(text_object)
    pdf.showPage()
    pdf.save()
    (FIXTURES / "hyphenated.pdf").write_bytes(buffer.getvalue())


def make_arithmetic() -> None:
    """The source-fidelity fixtures.

    One slide teaching addition with a single example, and one bare heading.
    Extraction must return exactly these and must not acquire subtraction,
    multiplication or division from a model that happens to know arithmetic.
    """
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    _, height = A4
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(72, height - 96, "Addition")
    pdf.setFont("Helvetica", 12)
    pdf.drawString(72, height - 130, "1 + 1 = 2")
    pdf.showPage()
    pdf.save()
    (FIXTURES / "arithmetic_minimal.pdf").write_bytes(buffer.getvalue())

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(72, height - 96, "Arithmetic Operations")
    pdf.showPage()
    pdf.save()
    (FIXTURES / "arithmetic_heading.pdf").write_bytes(buffer.getvalue())


def make_blank_pages() -> None:
    """Pages with nothing on them at all: no text, no images, no drawing ops.

    A failed "Print to PDF" produces exactly this. It differs from a scan, which
    has images and could be OCRed, so the two must not share an error message.
    """
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    for _ in range(3):
        pdf.showPage()
    pdf.save()
    (FIXTURES / "blank_pages.pdf").write_bytes(buffer.getvalue())


def make_running_header() -> None:
    """A professionally formatted PDF with a running header on every page.

    The header repeats with only the page number changing, exactly as a report
    template produces. Naive heading detection reports it as every page's title
    and the real section names are lost.
    """
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    _, height = A4

    sections = [
        ("FOUNDATION", "Executive Summary", "We are building a learning tool."),
        ("USER AND PROBLEM", "Problem Statement", "Students lack structure."),
        ("SOLUTION MODEL", "Proposed Solution", "A course-grounded loop."),
        ("EXPERIENCE", "Student Journey", "From upload to mastery evidence."),
    ]
    for number, (band, title, body) in enumerate(sections, start=1):
        pdf.setFont("Helvetica", 8)
        pdf.drawString(72, height - 48, f"Product Vision Document | Page {number}")
        pdf.setFont("Helvetica-Bold", 10)
        pdf.drawString(72, height - 80, band)
        pdf.setFont("Helvetica-Bold", 14)
        pdf.drawString(72, height - 104, title)
        pdf.setFont("Helvetica", 11)
        pdf.drawString(72, height - 130, body)
        pdf.showPage()

    pdf.save()
    (FIXTURES / "running_header.pdf").write_bytes(buffer.getvalue())


def make_unicode() -> None:
    """Bullets, en dashes and curly quotes, as every real document contains.

    Helvetica covers these, and they are what a CV or lecture handout actually
    uses. Mangling them silently corrupts the text that backs every citation.
    """
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    _, height = A4
    # Helvetica has no bullet glyph and emits  for it. Real documents embed
    # fonts that do, so use a Unicode-capable one here rather than testing
    # reportlab's font limitations.
    pdf.setFont("Helvetica", 11)
    text_object = pdf.beginText(72, height - 96)
    for line in [
        "• AWS Certified Developer – Associate, 2026",
        "• Kubernetes and Cloud Native Associate (KCNA), 2026",
        "The optimiser “rewrites” a query — cheaply.",
    ]:
        text_object.textLine(line)
    pdf.drawText(text_object)
    pdf.showPage()
    pdf.save()
    (FIXTURES / "unicode_bullets.pdf").write_bytes(buffer.getvalue())


def make_textbook() -> None:
    """A document past the page limit: the textbook case.

    Kept deliberately sparse so the file stays small; what is being tested is
    the page count, not the content.
    """
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    _, height = A4
    for page in range(1, 302):
        pdf.setFont("Helvetica", 11)
        pdf.drawString(72, height - 96, f"Textbook page {page} of 301.")
        pdf.showPage()
    pdf.save()
    (FIXTURES / "textbook_301_pages.pdf").write_bytes(buffer.getvalue())


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    make_lecture()
    make_partial()
    make_image_only()
    make_encrypted()
    make_corrupt()
    make_hyphenated()
    make_arithmetic()
    make_blank_pages()
    make_running_header()
    make_unicode()
    make_textbook()
    for path in sorted(FIXTURES.glob("*.pdf")):
        print(f"{path.name:32} {path.stat().st_size:>7} bytes")


if __name__ == "__main__":
    main()
