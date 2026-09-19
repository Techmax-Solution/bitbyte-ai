"""DOCX extraction."""

from __future__ import annotations

import io

import structlog
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.config import get_settings
from app.core.enums import MaterialType, ProcessingState
from app.extraction.base import (
    ExtractedUnit,
    ExtractionError,
    ExtractionResult,
)
from app.extraction.pdf import _normalise, score_confidence

logger = structlog.get_logger(__name__)

# Higher than the slide threshold: a heading with two words is an orphan.
MIN_USABLE_CHARS = 20

# Retrieval needs units small enough to be a precise citation.
MAX_SECTION_CHARS = 3000

# A level-4 heading is usually a sub-point, not a section of its own.
MAX_HEADING_DEPTH = 3


def _heading_level(paragraph: Paragraph) -> int | None:
    """Heading depth for a paragraph, or None if it is body text."""
    name = (paragraph.style.name or "").strip()
    if not name.lower().startswith("heading"):
        return None
    tail = name[len("heading"):].strip()
    if not tail.isdigit():
        return None
    return int(tail)


def _is_list(paragraph: Paragraph) -> bool:
    name = (paragraph.style.name or "").lower()
    return "list" in name


def _table_text(table: Table) -> str:
    """Flatten a table into pipe-separated rows, preserving row grouping."""
    lines = []
    for row in table.rows:
        cells = [_normalise(cell.text).replace("\n", " ") for cell in row.cells]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _iter_blocks(document):
    """Yield paragraphs and tables in document order."""
    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            yield Paragraph(child, document)
        elif tag == "tbl":
            yield Table(child, document)


class _Section:
    """Accumulates the blocks under one heading."""

    def __init__(self, heading: str | None, path: list[str]) -> None:
        self.heading = heading
        self.path = list(path)
        self.lines: list[str] = []

    @property
    def label(self) -> str | None:
        """Full heading path, e.g. "Joins > Inner Joins"."""
        return " > ".join(self.path) if self.path else None

    @property
    def text(self) -> str:
        parts = [self.heading] if self.heading else []
        parts.extend(self.lines)
        return "\n".join(p for p in parts if p).strip()


def _split_long(text: str, limit: int) -> list[str]:
    """Split overlong section text on paragraph boundaries."""
    if len(text) <= limit:
        return [text]

    parts: list[str] = []
    current: list[str] = []
    size = 0
    for line in text.split("\n"):
        if size + len(line) > limit and current:
            parts.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        parts.append("\n".join(current))
    return parts


def _has_child_section(sections: list[_Section], position: int) -> bool:
    """Whether the next section nests underneath this one."""
    current = sections[position]
    if not current.path:
        return False
    following = sections[position + 1] if position + 1 < len(sections) else None
    if following is None:
        return False
    return following.path[: len(current.path)] == current.path


class DocxExtractor:
    """Extracts text from Word documents, sectioned by heading."""

    def supports(self, material_type: MaterialType) -> bool:
        return material_type is MaterialType.DOCX

    def extract(self, data: bytes) -> ExtractionResult:
        """Read the document into heading-delimited sections."""
        document = self._open(data)
        sections = self._collect_sections(document)

        units: list[ExtractedUnit] = []
        skipped: list[int] = []
        empty_headings: list[str] = []
        reasons: dict[int, str] = {}
        index = 0

        for position, section in enumerate(sections):
            text = section.text
            if len(text) < MIN_USABLE_CHARS:
                # "METHODOLOGY" followed by its own subheadings is ordinary structure.
                # Reporting it would claim their material failed when it did not.
                if not _has_child_section(sections, position):
                    index += 1
                    skipped.append(index)
                    empty_headings.append(section.label or f"section {index}")
                    reasons[index] = "the heading has no content beneath it"
                continue

            for part in _split_long(text, MAX_SECTION_CHARS):
                index += 1
                units.append(
                    ExtractedUnit(
                        page_or_slide=index,
                        text=part,
                        raw_text=part,
                        confidence=score_confidence(part),
                        section=section.label,
                        metadata={
                            "heading_depth": len(section.path),
                            "char_count": len(part),
                        },
                    )
                )

        result = ExtractionResult(
            material_type=MaterialType.DOCX,
            units=units,
            total_pages=index,
            unreadable_pages=skipped,
            is_large=index > get_settings().large_document_warning_pages,
            unreadable_labels=empty_headings,
            gap_reasons=reasons,
        )

        if result.state is ProcessingState.FAILED:
            raise ExtractionError(
                code="no_readable_text",
                detail="Document contains no extractable text",
            )

        logger.info(
            "docx.extracted",
            sections=index,
            readable=len(units),
            skipped=len(skipped),
            state=result.state.value,
        )
        return result

    def _collect_sections(self, document) -> list[_Section]:
        """Walk the document, starting a new section at each heading."""
        # Text before the first heading still belongs somewhere.
        sections = [_Section(heading=None, path=[])]
        path: list[str] = []

        for block in _iter_blocks(document):
            if isinstance(block, Table):
                table_text = _table_text(block)
                if table_text:
                    sections[-1].lines.append(table_text)
                continue

            text = _normalise(block.text)
            if not text:
                continue

            level = _heading_level(block)
            if level is not None and level <= MAX_HEADING_DEPTH:
                # Trim the path back to this heading's depth, then extend it.
                path = path[: level - 1]
                path.append(text)
                sections.append(_Section(heading=text, path=path))
                continue

            if _is_list(block):
                text = f"- {text}"
            sections[-1].lines.append(text)

        # Dropped when the document starts with a heading and nothing preceded it.
        if sections and not sections[0].text:
            sections.pop(0)
        return sections

    def _open(self, data: bytes):
        """Open the document, converting library errors into stable codes."""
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
            return Document(io.BytesIO(data))
        except PackageNotFoundError as exc:
            raise ExtractionError(
                code="corrupt_docx", detail=type(exc).__name__
            ) from exc
        except Exception as exc:  # noqa: BLE001 - unknown parse failures
            raise ExtractionError(
                code="unreadable_docx", detail=type(exc).__name__
            ) from exc
