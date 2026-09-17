"""Source units: the faithful record of what a document actually contains.

A source unit is a traceable portion of the original material - a PDF page, a
slide, a DOCX section, an OCR region. It preserves the document as it was, and
nothing more.

This layer sits deliberately between extraction and retrieval:

    Original file -> Source units -> Retrieval chunks -> Embeddings

Keeping them apart means a change of chunking strategy is a re-chunk, not a
re-extraction, and the original structure stays recoverable. Collapsing the two
would make the retrieval artefact the only record of the document.

The hard rule of this layer: it records what the document says, never what a
model knows. A slide reading "Addition / 1 + 1 = 2" produces exactly that. Any
decomposition into subtraction or multiplication is inference, belongs to
Course Intelligence, and must be labelled as such there.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import MaterialType, ProcessingState

# Bumped when extraction behaviour changes in a way that alters output. Stored
# on every unit so content extracted by different versions stays distinguishable
# and debuggable rather than silently mixed.
EXTRACTOR_VERSION = "1.0.0"


class LocatorType(str, Enum):
    """How a unit points back into its material.

    Different formats locate content differently, and claiming otherwise
    fabricates a citation. A DOCX has no reliable page numbers, so it locates by
    heading path instead.
    """

    PAGE = "page"
    SLIDE = "slide"
    SECTION = "section"
    IMAGE = "image"


class ContentType(str, Enum):
    """What kind of block this is.

    `OTHER` exists so uncertain content is not forced into a confident
    classification it does not deserve.
    """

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
    """How the text was obtained.

    Kept separate from confidence because the distinction matters on its own:
    OCR text at 0.99 is still a machine's reading of a picture, and later phases
    may treat it differently from text the document actually stored.
    """

    NATIVE = "native"
    OCR = "ocr"


class ReliabilityBand(str, Enum):
    """Coarse reliability, for humans and for filtering."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNUSABLE = "unusable"


class ContentStatistics(BaseModel):
    """Objective measurements of how much content a unit holds.

    Deliberately separate from extraction confidence. A slide reading only
    "Multiplication" may extract with perfect confidence while holding almost no
    instructional content. Conflating the two would let a thin source look
    well-covered.

    These are measurements, not judgements. Whether a topic is adequately
    covered is a Course Intelligence decision, not an extraction one.
    """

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
        """Words per block, as a rough measure of substance.

        A title-only slide scores near 1; a dense paragraph scores far higher.
        """
        blocks = max(
            1,
            self.heading_count
            + self.paragraph_count
            + self.bullet_count
            + self.table_count,
        )
        return round(self.word_count / blocks, 2)


class SourceUnit(BaseModel):
    """One traceable portion of an uploaded material.

    Carries both `raw_text` and `normalized_text`: the first is what the parser
    returned, the second is cleaned for indexing. Keeping both means a
    normalisation bug can be diagnosed without re-reading the file, and the
    original remains available if normalisation ever needs revisiting.
    """

    model_config = ConfigDict(frozen=True)

    uuid: UUID = Field(default_factory=uuid4)
    material_uuid: UUID
    course_uuid: UUID

    material_type: MaterialType
    locator_type: LocatorType
    # 1-indexed, matching what the student sees on the page or in the slide
    # tray. None only where the format genuinely has no such position.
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
        """Coarse reliability band.

        Thresholds are parameters rather than constants so they can be tuned
        from configuration once real material has been measured.
        """
        if self.extraction_confidence >= high:
            return ReliabilityBand.HIGH
        if self.extraction_confidence >= medium:
            return ReliabilityBand.MEDIUM
        if self.extraction_confidence >= usable:
            return ReliabilityBand.LOW
        return ReliabilityBand.UNUSABLE

    def citation(self) -> str:
        """Human-readable pointer into the material.

        Never fabricates precision: a DOCX cites its heading path because its
        page numbers are computed at render time and are not in the file.
        """
        if self.locator_type is LocatorType.SECTION:
            return self.heading_path or self.heading or "section"
        if self.locator_value is None:
            return self.locator_type.value
        return f"{self.locator_type.value} {self.locator_value}"

    @property
    def is_reliable(self) -> bool:
        return self.reliability() in {ReliabilityBand.HIGH, ReliabilityBand.MEDIUM}


class ProcessedDocument(BaseModel):
    """Document-level outcome of one processing run.

    Summarises what was recovered and what was not, so Laravel can tell the
    student the truth about their material without reading every unit.
    """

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
    return datetime.now(timezone.utc)


# --- content classification ----------------------------------------------------

# Classification patterns. Each demands corroborating evidence rather than a
# single suggestive character: a semicolon ending a sentence is not code, and a
# pipe inside prose is not a table. A wrong label misleads later phases about
# what the source actually contains, which is worse than no label at all.

_FORMULA_HINT = re.compile(
    r"\d+\s*[+\-*/^]\s*\d+\s*=|[=≠≤≥±∑∫∏√∞≈×÷]\s*\d|[a-zA-Z]\s*\^\s*\d|[₀-₉⁰-⁹]"
)

# SQL or code keywords in a statement-like position, or a line that looks like a
# declaration. Requires more than one signal so a sentence mentioning "select"
# in passing is not mistaken for a query.
_CODE_HINT = re.compile(
    r"\b(SELECT\s+[\w*]+\s+FROM|INSERT\s+INTO|UPDATE\s+\w+\s+SET|"
    r"DELETE\s+FROM|CREATE\s+TABLE|JOIN\s+\w+\s+ON)\b"
    # A declaration must start a line and be followed by a name and a bracket,
    # so prose opening "Private by default" is not read as a Java field.
    r"|^\s*(def|class|function)\s+\w+\s*[(:]"
    r"|^\s*(import|from)\s+[\w.]+\s*$",
    re.MULTILINE,
)

_BULLET_LINE = re.compile(r"^\s*([-•*‣◦]|\d+[.)])\s+", re.MULTILINE)

# A table needs several rows that each split into the same column count, not a
# stray pipe in a sentence.
_TABLE_ROW = re.compile(r"^[^|\n]*\|[^|\n]*(\|[^|\n]*)*$", re.MULTILINE)


def _looks_like_table(text: str) -> bool:
    """Whether the text is a real delimited table.

    Requires at least three pipe-delimited lines agreeing on column count. A
    title page carrying "Version 1.0 | 12 September 2026" is prose that happens
    to contain a pipe, and calling it a table misreports the document.
    """
    rows = [line for line in text.split(chr(10)) if line.count("|") >= 1]
    if len(rows) < 3:
        return False
    widths = {line.count("|") for line in rows}
    return len(widths) == 1


def classify_content(text: str, has_heading: bool = False) -> ContentType:
    """Best-effort block classification.

    Deliberately conservative: uncertain content becomes PARAGRAPH or OTHER
    rather than being forced into a confident label. A wrong `FORMULA` tag would
    mislead later phases about what the source contains.
    """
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
    """Objective content statistics for a block of text.

    Counts what is there. Makes no judgement about whether it is enough.
    """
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
