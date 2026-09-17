"""OCR provider.

Reads pages that carry no text layer: scans, photographs, and documents whose
characters were converted to vector outlines by a virtual printer.

Used only as a fallback. Local extraction is free, faster and - as testing on
real files showed - produces *higher* confidence than OCR on any PDF that has a
text layer. OCR earns its place on exactly the pages local extraction cannot
read at all.

Behind an interface so the engine can change without the extractors knowing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import structlog

from app.core.config import get_settings

logger = structlog.get_logger(__name__)


class OcrUnavailable(Exception):
    """OCR is not configured or cannot be reached.

    Distinct from "OCR ran and found nothing": the first is an operational
    problem that may resolve, the second is a fact about the document.
    """


@dataclass
class OcrPage:
    """Text recovered from one page, with the engine's own confidence."""

    page_number: int
    text: str
    confidence: float
    word_count: int = 0


@dataclass
class OcrResult:
    pages: list[OcrPage] = field(default_factory=list)
    engine: str = "unknown"

    def page(self, number: int) -> OcrPage | None:
        return next((p for p in self.pages if p.page_number == number), None)


class OcrProvider(Protocol):
    """Reads text from a document that has no usable text layer."""

    @property
    def is_configured(self) -> bool: ...

    def read(self, data: bytes) -> OcrResult: ...


class AzureDocumentIntelligenceOcr:
    """Azure Document Intelligence, prebuilt-read model.

    Chosen over a local engine because it returns calibrated per-word confidence
    scores, which the assessment-safety gate needs. On a real 9-page document
    whose text had been converted to outlines it recovered every page at 0.99
    mean confidence, with 10 of 2281 words below the 0.75 threshold.

    Note it is PDF-only here by design. On PPTX it returns a flat word list with
    no line grouping, losing the titles, speaker notes and table structure the
    local extractor preserves, so decks must never be sent to it.
    """

    ENGINE = "azure-document-intelligence"

    def __init__(self, endpoint: str | None = None, key: str | None = None) -> None:
        settings = get_settings()
        self._endpoint = (endpoint or settings.azure_docint_endpoint).strip()
        self._key = (key or settings.azure_docint_key).strip()

    @property
    def is_configured(self) -> bool:
        return bool(self._endpoint and self._key)

    def read(self, data: bytes) -> OcrResult:
        """Send the document for OCR and return per-page text and confidence."""
        if not self.is_configured:
            raise OcrUnavailable("Azure endpoint or key is not configured")

        try:
            from azure.ai.documentintelligence import DocumentIntelligenceClient
            from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
            from azure.core.credentials import AzureKeyCredential
            from azure.core.exceptions import AzureError
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise OcrUnavailable(
                "azure-ai-documentintelligence is not installed"
            ) from exc

        client = DocumentIntelligenceClient(
            self._endpoint, AzureKeyCredential(self._key)
        )

        try:
            poller = client.begin_analyze_document(
                "prebuilt-read", AnalyzeDocumentRequest(bytes_source=data)
            )
            analysed = poller.result()
        except AzureError as exc:
            # Network and service failures are transient; the caller decides
            # whether to retry. A document that simply has no text is not an
            # error and comes back as an empty result instead.
            raise OcrUnavailable(type(exc).__name__) from exc

        pages = []
        for page in analysed.pages or []:
            words = page.words or []
            text = "\n".join(line.content for line in (page.lines or []))
            confidences = [w.confidence for w in words if w.confidence is not None]
            pages.append(
                OcrPage(
                    page_number=page.page_number,
                    text=text,
                    confidence=(
                        sum(confidences) / len(confidences) if confidences else 0.0
                    ),
                    word_count=len(words),
                )
            )

        logger.info(
            "ocr.completed",
            engine=self.ENGINE,
            pages=len(pages),
            pages_with_text=sum(1 for p in pages if p.text.strip()),
        )
        return OcrResult(pages=pages, engine=self.ENGINE)


class NullOcr:
    """Stand-in used when no OCR engine is configured.

    Keeps the extractors free of conditionals: they always have a provider, and
    an unconfigured one simply never recovers anything.
    """

    @property
    def is_configured(self) -> bool:
        return False

    def read(self, data: bytes) -> OcrResult:
        raise OcrUnavailable("No OCR provider is configured")


def get_ocr_provider() -> OcrProvider:
    """Return the configured provider, or a no-op if none is set up."""
    azure = AzureDocumentIntelligenceOcr()
    return azure if azure.is_configured else NullOcr()
