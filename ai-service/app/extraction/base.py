"""Extraction contract shared by every format.

PDF, PPTX and DOCX differ in how they store text but must agree on what they
produce: units of text that each know exactly where they came from, and an
honest confidence in how well they were read.

The unit is a page (PDF), a slide (PPTX) or a section (DOCX). Chunking into
retrieval-sized pieces happens later, in Phase 2. Keeping extraction at the page
level means a citation can always name a page the student can open.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from app.core.enums import MaterialType, ProcessingState


class ExtractionError(Exception):
    """A file cannot be extracted at all.

    `code` is user-safe and stable; it is what the student eventually sees
    translated into plain language. It must never contain file content.
    """

    def __init__(self, code: str, detail: str | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class ExtractedUnit:
    """One page, slide or section of a document.

    `page_or_slide` is 1-indexed to match what a student sees, so a citation
    reads "page 6" rather than "page 5" for the sixth page.

    `confidence` is how well this unit was READ, not how important it is. A clean
    text page scores high; a page whose text came from a poor scan scores low and
    is barred from backing anything graded.
    """

    page_or_slide: int
    text: str
    # What the parser returned, before normalisation. Kept so a normalisation
    # bug can be diagnosed without re-reading the file, and so the original is
    # still available if normalisation ever needs revisiting.
    raw_text: str = ""
    confidence: float = 0.0
    section: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


@dataclass
class ExtractionResult:
    """Everything recovered from one file, plus an honest account of the gaps.

    `unreadable_pages` is the part that matters most. A document where three
    pages failed is not a failure, and it is not a clean success either; it is a
    partial result that must say which pages are missing so the student knows
    what their course map does not cover.
    """

    material_type: MaterialType
    units: list[ExtractedUnit]
    total_pages: int
    unreadable_pages: list[int] = field(default_factory=list)
    # Within the hard limit but large enough that it may be a textbook rather
    # than course material. Laravel can warn the student; it is not an error.
    is_large: bool = False
    # Why each gap could not be read, keyed by page/slide/section number. The
    # PRD requires identifying the affected parts, not just flagging that
    # something failed: a student who knows slide 10 is an image can replace it,
    # whereas "processing incomplete" leaves them with nothing to act on.
    unreadable_labels: list[str] = field(default_factory=list)
    gap_reasons: dict[int, str] = field(default_factory=dict)

    def describe_gaps(self) -> list[str]:
        """One human-readable line per gap, for the UI and the CLI."""
        unit = {
            MaterialType.PPTX: "slide",
            MaterialType.DOCX: "section",
        }.get(self.material_type, "page")

        described = []
        for number in self.unreadable_pages:
            reason = self.gap_reasons.get(number, "no readable text")
            label = self.unreadable_labels[
                self.unreadable_pages.index(number)
            ] if len(self.unreadable_labels) == len(self.unreadable_pages) else None
            name = f'"{label}"' if label else f"{unit} {number}"
            described.append(f"{name}: {reason}")
        return described

    @property
    def state(self) -> ProcessingState:
        """How this result should be reported to the student.

        FAILED when nothing readable came out at all, PARTIAL when some pages
        were lost, READY when the document was fully read.
        """
        if not self.units:
            return ProcessingState.FAILED
        if self.unreadable_pages:
            return ProcessingState.PARTIAL
        return ProcessingState.READY

    @property
    def mean_confidence(self) -> float:
        """Average read confidence across recovered units, 0.0 if none."""
        if not self.units:
            return 0.0
        return sum(u.confidence for u in self.units) / len(self.units)


class Extractor(Protocol):
    """Turns a file's bytes into located units of text."""

    def supports(self, material_type: MaterialType) -> bool: ...

    def extract(self, data: bytes) -> ExtractionResult: ...
