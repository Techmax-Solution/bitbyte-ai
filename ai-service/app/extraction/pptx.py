"""PPTX extraction.

Reads a deck slide by slide, keeping the slide number attached to every piece so
a citation reads "slide 14" and resolves to something the student can open.

Slides differ from PDF pages in ways that matter here:

- They are structured. A slide has a title, body shapes, tables and speaker
  notes, and those parts deserve different treatment rather than being flattened
  into one blob.
- They have no inherent reading order. Shapes are stored in the order they were
  added, which for a deck edited over a semester is rarely the order a reader
  sees. We sort by position instead.
- They are legitimately terse. A slide holding six words is normal, not a
  failed read, so the "too little text" rule has to be gentler than for PDFs.
"""

from __future__ import annotations

import io

import structlog
from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.exc import PackageNotFoundError

from app.core.config import get_settings
from app.core.enums import MaterialType, ProcessingState
from app.extraction.base import (
    ExtractedUnit,
    ExtractionError,
    ExtractionResult,
)
from app.extraction.pdf import _normalise, score_confidence

logger = structlog.get_logger(__name__)

# A slide with fewer than this many characters carries no usable content. Set
# well below the PDF threshold because slides are meant to be sparse: a title
# plus two bullets can be a legitimate, fully readable slide.
MIN_USABLE_CHARS = 8

_TITLE_PLACEHOLDERS = {
    PP_PLACEHOLDER.TITLE,
    PP_PLACEHOLDER.CENTER_TITLE,
    PP_PLACEHOLDER.SUBTITLE,
    PP_PLACEHOLDER.VERTICAL_TITLE,
}

# Placeholders that hold slide furniture rather than content. Their text is the
# page number or a repeated footer, which would otherwise be extracted as though
# the lecturer had written it, polluting every chunk and its embedding.
_FURNITURE_PLACEHOLDERS = {
    PP_PLACEHOLDER.SLIDE_NUMBER,
    PP_PLACEHOLDER.FOOTER,
    PP_PLACEHOLDER.DATE,
}

# A title line is short and does not read like a sentence. Used only when the
# deck provides no title placeholder, which is common in designed decks where
# the title is an ordinary text box.
MAX_INFERRED_TITLE_CHARS = 70


def _is_title(shape) -> bool:
    """Whether a shape is the slide's title placeholder."""
    if not shape.is_placeholder:
        return False
    try:
        return shape.placeholder_format.type in _TITLE_PLACEHOLDERS
    except (AttributeError, ValueError):
        return False


def _is_furniture(shape) -> bool:
    """Whether a shape holds slide furniture rather than authored content."""
    if not shape.is_placeholder:
        return False
    try:
        return shape.placeholder_format.type in _FURNITURE_PLACEHOLDERS
    except (AttributeError, ValueError):
        return False


def _infer_title(text: str) -> str | None:
    """Best-effort title from a slide's own text.

    Designed decks routinely put the title in a plain text box or a picture
    placeholder rather than a title placeholder, so relying on the placeholder
    type alone leaves those slides unlabelled. Takes the first line when it is
    short and does not end like a sentence.
    """
    for line in text.split("\n"):
        candidate = line.strip()
        if len(candidate) < 3:
            continue
        if len(candidate) > MAX_INFERRED_TITLE_CHARS or candidate.endswith(
            (".", ",", ";", ":")
        ):
            return None
        return candidate
    return None


def _reading_order(shape) -> tuple[int, int]:
    """Sort key placing shapes top-to-bottom, then left-to-right.

    Shape order in the file reflects how the deck was edited, not how it reads.
    A lecturer who adds a bullet to slide 3 in week 10 appends it to the end of
    the shape list, so without this the text comes out in the wrong order and
    every downstream summary inherits the scrambling.

    Positions are rounded into coarse bands so that shapes sitting at visually
    the same height are not reordered by a few thousand EMU of drift.
    """
    top = shape.top if shape.top is not None else 0
    left = shape.left if shape.left is not None else 0
    # 1 inch = 914400 EMU; ~0.1 inch bands.
    return (round(top / 91440), round(left / 91440))


def _table_text(table) -> str:
    """Flatten a table into readable lines.

    Rows become " | "-separated lines. This keeps row grouping intact, which is
    what makes a comparison table still make sense as plain text.
    """
    lines = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _shape_text(shape) -> str:
    """Extract text from one shape, including grouped shapes and tables."""
    if shape.has_table:
        return _table_text(shape.table)

    # Grouped shapes hold their own children and would otherwise be skipped.
    if shape.shape_type is not None and shape.has_text_frame is False:
        try:
            children = sorted(shape.shapes, key=_reading_order)
        except AttributeError:
            return ""
        return "\n".join(filter(None, (_shape_text(c) for c in children)))

    if shape.has_text_frame:
        return shape.text_frame.text.strip()

    return ""


def _clean(text: str) -> str:
    """Collapse the ragged whitespace decks accumulate, preserving line breaks.

    Applies the same Unicode normalisation as PDF text, so the same sentence
    hashes identically whichever format it arrived in. Without that, a lecturer
    who publishes both a deck and a PDF of the same content produces two chunks
    that duplicate detection cannot recognise as the same.
    """
    lines = [_normalise(line) for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def _count_pictures(slide) -> int:
    """Pictures on a slide, counted even when its text extracted fine.

    A slide can read as a complete success while its diagram carries the actual
    teaching point. Recording this lets coverage stay honest.
    """
    return sum(
        1 for shape in slide.shapes if "PICTURE" in str(shape.shape_type or "")
    )


def _describe_empty_slide(slide) -> str:
    """Why a slide produced no text.

    A slide holding a diagram is a different problem from an empty placeholder:
    the first needs replacing with something readable, the second is usually a
    layout artefact the student can ignore. Saying which saves them opening the
    deck to find out.
    """
    pictures = 0
    charts = 0
    for shape in slide.shapes:
        kind = str(shape.shape_type or "")
        if "PICTURE" in kind:
            pictures += 1
        elif "CHART" in kind or "DIAGRAM" in kind:
            charts += 1

    if charts:
        return "contains only a chart or diagram"
    if pictures == 1:
        return "contains only an image"
    if pictures > 1:
        return f"contains only {pictures} images"
    return "no text on the slide"


class PptxExtractor:
    """Extracts text from PowerPoint decks one slide at a time."""

    def supports(self, material_type: MaterialType) -> bool:
        return material_type is MaterialType.PPTX

    def extract(self, data: bytes) -> ExtractionResult:
        """Read every slide, or explain why the deck cannot be read.

        Raises ExtractionError for whole-file problems. Individual empty slides
        are recorded as gaps, because a title-only or image-only slide is common
        and the rest of the deck is still useful.
        """
        presentation = self._open(data)
        slides = list(presentation.slides)

        units: list[ExtractedUnit] = []
        unreadable: list[int] = []
        reasons: dict[int, str] = {}

        for index, slide in enumerate(slides, start=1):
            try:
                unit = self._extract_slide(slide, index)
            except Exception:  # noqa: BLE001 - one bad slide must not fail the deck
                logger.warning("pptx.slide_extract_failed", slide=index)
                unreadable.append(index)
                reasons[index] = "the slide could not be parsed"
                continue

            if unit is None:
                # Image-only or empty slide: a real gap in coverage, recorded
                # rather than silently skipped.
                unreadable.append(index)
                reasons[index] = _describe_empty_slide(slide)
                continue

            units.append(unit)

        result = ExtractionResult(
            material_type=MaterialType.PPTX,
            units=units,
            total_pages=len(slides),
            unreadable_pages=unreadable,
            gap_reasons=reasons,
            is_large=len(slides) > get_settings().large_document_warning_pages,
        )

        if result.state is ProcessingState.FAILED:
            raise ExtractionError(
                code="no_readable_text",
                detail=f"No extractable text across {len(slides)} slide(s)",
            )

        logger.info(
            "pptx.extracted",
            slides=len(slides),
            readable=len(units),
            unreadable=len(unreadable),
            state=result.state.value,
        )
        return result

    def _extract_slide(self, slide, index: int) -> ExtractedUnit | None:
        """Build one unit from a slide, or None if it holds no usable text."""
        title = ""
        body_parts: list[str] = []

        for shape in sorted(slide.shapes, key=_reading_order):
            if _is_furniture(shape):
                # Slide numbers and footers are not content the lecturer wrote.
                continue
            text = _clean(_shape_text(shape))
            if not text:
                continue
            if not title and _is_title(shape):
                title = text
                continue
            body_parts.append(text)

        notes = self._notes(slide)

        # Speaker notes are kept because lecturers often put the actual
        # explanation there while the slide holds only headings. They are marked
        # so that generation can tell slide content from spoken commentary.
        sections = [part for part in (title, "\n".join(body_parts)) if part]
        if notes:
            sections.append(f"[Speaker notes] {notes}")

        text = "\n\n".join(sections)
        if len(text.strip()) < MIN_USABLE_CHARS:
            return None

        # Fall back to inferring the title from the slide's own first line when
        # the deck used a plain text box instead of a title placeholder.
        section = title or _infer_title("\n".join(body_parts))

        return ExtractedUnit(
            page_or_slide=index,
            text=text,
            raw_text=text,
            # Scored on slide text only: notes are commentary, and letting them
            # prop up a sparse slide would overstate how well it was read.
            confidence=score_confidence("\n".join(filter(None, [title, *body_parts]))),
            section=section,
            metadata={
                "has_notes": bool(notes),
                "char_count": len(text),
                "image_count": _count_pictures(slide),
                "has_unread_visuals": _count_pictures(slide) > 0,
            },
        )

    def _notes(self, slide) -> str:
        """Speaker notes for a slide, empty when absent."""
        try:
            if not slide.has_notes_slide:
                return ""
            return _clean(slide.notes_slide.notes_text_frame.text)
        except (AttributeError, ValueError):
            return ""

    def _open(self, data: bytes) -> Presentation:
        """Open the deck, converting library errors into stable codes."""
        settings = get_settings()

        if not data:
            raise ExtractionError(code="empty_file", detail="Zero bytes received")

        if len(data) > settings.max_file_bytes:
            raise ExtractionError(
                code="file_too_large",
                detail=(
                    f"{len(data) // (1024 * 1024)}MB exceeds the "
                    f"{settings.max_file_bytes // (1024 * 1024)}MB limit"
                ),
            )

        try:
            presentation = Presentation(io.BytesIO(data))
        except PackageNotFoundError as exc:
            raise ExtractionError(
                code="corrupt_pptx", detail=type(exc).__name__
            ) from exc
        except Exception as exc:  # noqa: BLE001 - unknown parse failures
            raise ExtractionError(
                code="unreadable_pptx", detail=type(exc).__name__
            ) from exc

        slide_count = len(presentation.slides)
        if slide_count == 0:
            raise ExtractionError(
                code="empty_pptx", detail="Presentation has no slides"
            )

        # Checked before reading any slide, so an oversized deck is refused
        # immediately rather than after parsing every shape.
        if slide_count > settings.max_pages:
            raise ExtractionError(
                code="document_too_long",
                detail=(
                    f"{slide_count} slides exceeds the {settings.max_pages}-slide "
                    "limit; upload the decks this course covers"
                ),
            )

        return presentation
