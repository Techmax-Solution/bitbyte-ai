"""Source units: the faithful record of what a document actually contains."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import MaterialType, ProcessingState

# Stored per unit, so content from different versions stays distinguishable.
EXTRACTOR_VERSION = "1.0.0"


class LocatorType(str, Enum):
    """How a unit points back into its material."""

    PAGE = "page"
    SLIDE = "slide"
    SECTION = "section"
    IMAGE = "image"


class ContentType(str, Enum):
    """What kind of block this is."""

    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    BULLET = "bullet"
    TABLE = "table"
    FORMULA = "formula"
    CODE = "code"
    CAPTION = "caption"
    SPEAKER_NOTES = "speaker_notes"
    OTHER = "other"


class ExtractionMethod(str, Enum):
    """How the text was obtained."""

    NATIVE = "native"
    OCR = "ocr"


class ReliabilityBand(str, Enum):
    """Coarse reliability, for humans and for filtering."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNUSABLE = "unusable"


class ContentStatistics(BaseModel):
    """Objective measurements of how much content a unit holds."""

    character_count: int = 0
    word_count: int = 0
    heading_count: int = 0
    paragraph_count: int = 0
    bullet_count: int = 0
    table_count: int = 0
    formula_count: int = 0
    code_count: int = 0
    image_count: int = 0

    @property
    def text_density(self) -> float:
        """Words per block, as a rough measure of substance."""
        blocks = max(
            1,
            self.heading_count
            + self.paragraph_count
            + self.bullet_count
            + self.table_count,
        )
        return round(self.word_count / blocks, 2)


class SourceUnit(BaseModel):
    """One traceable portion of an uploaded material."""

    model_config = ConfigDict(frozen=True)

    uuid: UUID = Field(default_factory=uuid4)
    material_uuid: UUID
    course_uuid: UUID

    material_type: MaterialType
    locator_type: LocatorType
    # 1-indexed, as the student sees it. None only where there is no such position.
    locator_value: int | None = None
    heading: str | None = None
    heading_path: str | None = None

    raw_text: str
    normalized_text: str
    content_type: ContentType = ContentType.OTHER
    sequence: int = 0

    extraction_method: ExtractionMethod = ExtractionMethod.NATIVE
    extraction_confidence: float = Field(ge=0.0, le=1.0)
    statistics: ContentStatistics = Field(default_factory=ContentStatistics)

    content_hash: str
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    extractor_version: str = EXTRACTOR_VERSION

    def reliability(
        self, high: float = 0.85, medium: float = 0.60, usable: float = 0.30
    ) -> ReliabilityBand:
        """Coarse reliability band."""
        if self.extraction_confidence >= high:
            return ReliabilityBand.HIGH
        if self.extraction_confidence >= medium:
            return ReliabilityBand.MEDIUM
        if self.extraction_confidence >= usable:
            return ReliabilityBand.LOW
        return ReliabilityBand.UNUSABLE

    def citation(self) -> str:
        """Human-readable pointer into the material."""
        if self.locator_type is LocatorType.SECTION:
            return self.heading_path or self.heading or "section"
        if self.locator_value is None:
            return self.locator_type.value
        return f"{self.locator_type.value} {self.locator_value}"

    @property
    def is_reliable(self) -> bool:
        return self.reliability() in {ReliabilityBand.HIGH, ReliabilityBand.MEDIUM}


class ProcessedDocument(BaseModel):
    """Document-level outcome of one processing run."""

    uuid: UUID = Field(default_factory=uuid4)
    material_uuid: UUID
    course_uuid: UUID

    material_type: MaterialType
    file_hash: str
    file_bytes: int = 0

    processing_status: ProcessingState
    extractor_version: str = EXTRACTOR_VERSION

    total_source_units: int = 0
    reliable_source_units: int = 0
    uncertain_source_units: int = 0
    failed_locators: list[int] = Field(default_factory=list)

    overall_extraction_confidence: float = 0.0
    native_extraction_used: bool = False
    ocr_used: bool = False

    statistics: ContentStatistics = Field(default_factory=ContentStatistics)
    warnings: list[str] = Field(default_factory=list)
    failure_code: str | None = None

    processing_started_at: datetime | None = None
    processing_completed_at: datetime | None = None

    @property
    def duration_seconds(self) -> float | None:
        if not (self.processing_started_at and self.processing_completed_at):
            return None
        delta = self.processing_completed_at - self.processing_started_at
        return round(delta.total_seconds(), 3)


def content_hash(text: str) -> str:
    """Stable fingerprint of a unit's text, for duplicate detection."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> datetime:
    return datetime.now(UTC)


# --- content classification ----------------------------------------------------

# Each demands corroborating evidence: a semicolon is not code and a pipe is
# not a table. A wrong label is worse than none.

_FORMULA_HINT = re.compile(
    r"\d+\s*[+\-*/^]\s*\d+\s*=|[=≠≤≥±∑∫∏√∞≈×÷]\s*\d|[a-zA-Z]\s*\^\s*\d|[₀-₉⁰-⁹]"
)

# More than one signal, so a sentence mentioning "select" is not a query.
_CODE_HINT = re.compile(
    r"\b(SELECT\s+[\w*]+\s+FROM|INSERT\s+INTO|UPDATE\s+\w+\s+SET|"
    r"DELETE\s+FROM|CREATE\s+TABLE|JOIN\s+\w+\s+ON)\b"
    # So prose opening "Private by default" is not read as a Java field.
    r"|^\s*(def|class|function)\s+\w+\s*[(:]"
    r"|^\s*(import|from)\s+[\w.]+\s*$",
    re.MULTILINE,
)

_BULLET_LINE = re.compile(r"^\s*([-•*‣◦]|\d+[.)])\s+", re.MULTILINE)

# Several rows of equal column count, not a stray pipe in a sentence.
_TABLE_ROW = re.compile(r"^[^|\n]*\|[^|\n]*(\|[^|\n]*)*$", re.MULTILINE)


def _looks_like_table(text: str) -> bool:
    """Whether the text is a real delimited table."""
    rows = [line for line in text.split(chr(10)) if line.count("|") >= 1]
    if len(rows) < 3:
        return False
    widths = {line.count("|") for line in rows}
    return len(widths) == 1


def classify_content(text: str, has_heading: bool = False) -> ContentType:
    """Best-effort block classification."""
    stripped = text.strip()
    if not stripped:
        return ContentType.OTHER

    if _looks_like_table(stripped):
        return ContentType.TABLE
    if _CODE_HINT.search(stripped):
        return ContentType.CODE
    if _FORMULA_HINT.search(stripped) and len(stripped) < 200:
        return ContentType.FORMULA
    if _BULLET_LINE.search(stripped):
        return ContentType.BULLET
    if has_heading:
        return ContentType.HEADING
    if len(stripped) < 80 and "\n" not in stripped and not stripped.endswith("."):
        return ContentType.TITLE
    return ContentType.PARAGRAPH


def measure(text: str, image_count: int = 0) -> ContentStatistics:
    """Objective content statistics for a block of text."""
    lines = [line for line in text.split("\n") if line.strip()]
    bullets = len(_BULLET_LINE.findall(text))
    tables = 1 if _looks_like_table(text) else 0
    formulas = len(_FORMULA_HINT.findall(text))
    code = 1 if _CODE_HINT.search(text) else 0

    # A short line that is not a sentence is most likely a heading.
    headings = sum(
        1
        for line in lines
        if len(line.strip()) <= 80 and not line.strip().endswith((".", ",", ";"))
    )
    paragraphs = max(0, len(lines) - headings - bullets)

    return ContentStatistics(
        character_count=len(text),
        word_count=len(text.split()),
        heading_count=headings,
        paragraph_count=paragraphs,
        bullet_count=bullets,
        table_count=tables,
        formula_count=formulas,
        code_count=code,
        image_count=image_count,
    )
