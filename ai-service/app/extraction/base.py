"""Extraction contract shared by every format."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from app.core.enums import MaterialType, ProcessingState


class ExtractionError(Exception):
    """A file cannot be extracted at all."""

    def __init__(self, code: str, detail: str | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class ExtractedUnit:
    """One page, slide or section of a document."""

    page_or_slide: int
    text: str
    # Kept so a normalisation bug can be diagnosed without re-reading the file.
    raw_text: str = ""
    confidence: float = 0.0
    section: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


@dataclass
class ExtractionResult:
    """Everything recovered from one file, plus an honest account of the gaps."""

    material_type: MaterialType
    units: list[ExtractedUnit]
    total_pages: int
    unreadable_pages: list[int] = field(default_factory=list)
    # Possibly a textbook. Laravel can warn the student; it is not an error.
    is_large: bool = False
    # The PRD requires identifying the affected parts: a student told slide 10
    # is an image can replace it, where "processing incomplete" gives nothing.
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
        """How this result should be reported to the student."""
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
