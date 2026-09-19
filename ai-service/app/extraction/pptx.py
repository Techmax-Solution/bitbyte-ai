"""PPTX extraction."""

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

# Well below the PDF threshold: slides are meant to be sparse.
MIN_USABLE_CHARS = 8

_TITLE_PLACEHOLDERS = {
    PP_PLACEHOLDER.TITLE,
    PP_PLACEHOLDER.CENTER_TITLE,
    PP_PLACEHOLDER.SUBTITLE,
    PP_PLACEHOLDER.VERTICAL_TITLE,
}

# Page numbers and footers, which would otherwise pollute every chunk.
_FURNITURE_PLACEHOLDERS = {
    PP_PLACEHOLDER.SLIDE_NUMBER,
    PP_PLACEHOLDER.FOOTER,
    PP_PLACEHOLDER.DATE,
}

# Used only when the deck has no title placeholder, common in designed decks.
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
    """Best-effort title from a slide's own text."""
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
    """Sort key placing shapes top-to-bottom, then left-to-right."""
    top = shape.top if shape.top is not None else 0
    left = shape.left if shape.left is not None else 0
    # 1 inch = 914400 EMU; ~0.1 inch bands.
    return (round(top / 91440), round(left / 91440))


def _table_text(table) -> str:
    """Flatten a table into readable lines."""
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
    """Collapse the ragged whitespace decks accumulate, preserving line breaks."""
    lines = [_normalise(line) for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def _count_pictures(slide) -> int:
    """Pictures on a slide, counted even when its text extracted fine."""
    return sum(
        1 for shape in slide.shapes if "PICTURE" in str(shape.shape_type or "")
    )


def _describe_empty_slide(slide) -> str:
    """Why a slide produced no text."""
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
        """Read every slide, or explain why the deck cannot be read."""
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
                # A real gap in coverage, recorded rather than silently skipped.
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

        # Lecturers often put the explanation here. Marked, so generation can tell
        # slide content from spoken commentary.
        sections = [part for part in (title, "\n".join(body_parts)) if part]
        if notes:
            sections.append(f"[Speaker notes] {notes}")

        text = "\n\n".join(sections)
        if len(text.strip()) < MIN_USABLE_CHARS:
            return None

        # For decks using a plain text box instead of a title placeholder.
        section = title or _infer_title("\n".join(body_parts))

        return ExtractedUnit(
            page_or_slide=index,
            text=text,
            raw_text=text,
            # Notes are commentary; letting them prop up a sparse slide overstates it.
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

        # Checked first, so an oversized deck is refused before parsing every shape.
        if slide_count > settings.max_pages:
            raise ExtractionError(
                code="document_too_long",
                detail=(
                    f"{slide_count} slides exceeds the {settings.max_pages}-slide "
                    "limit; upload the decks this course covers"
                ),
            )

        return presentation
