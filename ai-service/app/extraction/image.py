"""Image extraction.

A photographed whiteboard or a scanned handout has no text layer at all, so
unlike the document formats there is no native path: OCR is the only option.

That makes confidence handling more important here than anywhere else. OCR text
is a machine's reading of a picture, and a misread formula that enters a quiz
question - cited to an image the student can open and check - breaks the
citation guarantee the product rests on. So image units carry the engine's own
confidence, are marked as OCR-derived, and stay subject to the same assessment
threshold as any other text.

Handwriting is explicitly out of MVP scope. Nothing here attempts to detect it;
handwritten material will simply score poorly and be reported as such, which is
the honest outcome.
"""

from __future__ import annotations

import io

import structlog

from app.core.config import get_settings
from app.core.enums import MaterialType, ProcessingState
from app.extraction.base import (
    ExtractedUnit,
    ExtractionError,
    ExtractionResult,
)
from app.extraction.pdf import _normalise
from app.providers.ocr import OcrProvider, OcrUnavailable, get_ocr_provider

logger = structlog.get_logger(__name__)

# Below this an image holds too little recovered text to be a useful source.
# Lower than the PDF threshold because a photographed diagram label or a single
# whiteboard line is legitimately short.
MIN_USABLE_CHARS = 10

# Images smaller than this in either dimension are almost certainly icons or
# thumbnails rather than readable material, and OCR on them wastes a call.
MIN_DIMENSION_PX = 100

SUPPORTED_FORMATS = frozenset({"JPEG", "PNG", "TIFF", "BMP", "WEBP", "GIF"})


class ImageExtractor:
    """Recovers text from an uploaded image using OCR."""

    def __init__(self, ocr: OcrProvider | None = None) -> None:
        self._ocr = ocr

    @property
    def ocr(self) -> OcrProvider:
        # Resolved lazily so constructing an extractor never touches config.
        if self._ocr is None:
            self._ocr = get_ocr_provider()
        return self._ocr

    def supports(self, material_type: MaterialType) -> bool:
        return material_type is MaterialType.IMAGE

    def extract(self, data: bytes) -> ExtractionResult:
        """Read an image, or explain precisely why it cannot be read."""
        width, height, image_format = self._inspect(data)

        if not get_settings().ocr_enabled:
            raise ExtractionError(
                code="ocr_disabled",
                detail="An image can only be read by OCR, which is switched off",
            )
        if not self.ocr.is_configured:
            raise ExtractionError(
                code="ocr_not_configured",
                detail="An image can only be read by OCR, which is not configured",
            )

        try:
            ocr_result = self.ocr.read(data)
        except OcrUnavailable as exc:
            # Transient: the caller may retry, unlike a genuinely unreadable file.
            raise ExtractionError(code="ocr_failed", detail=str(exc)) from exc

        page = ocr_result.pages[0] if ocr_result.pages else None
        text = _normalise(page.text) if page else ""

        if len(text) < MIN_USABLE_CHARS:
            raise ExtractionError(
                code="no_readable_content",
                detail=(
                    "No readable text was found in this image. It may be a "
                    "photograph, a diagram, or handwriting, which is not "
                    "supported."
                ),
            )

        warnings: list[str] = []
        if page.confidence < get_settings().ocr_min_confidence:
            warnings.append("low_ocr_confidence")
        if min(width, height) < 600:
            # Not a failure, but worth surfacing: small images OCR poorly and
            # the student can usually supply a better photograph.
            warnings.append("low_resolution")

        unit = ExtractedUnit(
            page_or_slide=1,
            text=text,
            raw_text=page.text,
            confidence=round(page.confidence, 3),
            section=None,
            metadata={
                "char_count": len(text),
                "image_width": width,
                "image_height": height,
                "image_format": image_format,
                "ocr_engine": ocr_result.engine,
                "ocr_word_count": page.word_count,
                "from_ocr": True,
                # An image IS the visual; there is no separate unread diagram.
                "image_count": 1,
                "has_unread_visuals": False,
                "warnings": warnings,
            },
        )

        logger.info(
            "image.extracted",
            width=width,
            height=height,
            format=image_format,
            confidence=unit.confidence,
            warnings=warnings,
        )

        return ExtractionResult(
            material_type=MaterialType.IMAGE,
            units=[unit],
            total_pages=1,
            unreadable_pages=[],
        )

    def _inspect(self, data: bytes) -> tuple[int, int, str]:
        """Read the image's real format and size from its bytes.

        Inspects the file itself rather than trusting a declared type, since the
        extension is user-supplied and may be wrong or deliberately misleading.
        """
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
            from PIL import Image, UnidentifiedImageError
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ExtractionError(
                code="unexpected_processing_error", detail="Pillow is not installed"
            ) from exc

        try:
            with Image.open(io.BytesIO(data)) as image:
                # verify() consumes the file object, so read the attributes first.
                width, height = image.size
                image_format = image.format or "UNKNOWN"
        except UnidentifiedImageError as exc:
            raise ExtractionError(
                code="file_corrupted",
                detail="The file is not a readable image",
            ) from exc
        except Exception as exc:  # noqa: BLE001 - unknown decode failures
            raise ExtractionError(
                code="file_corrupted", detail=type(exc).__name__
            ) from exc

        if image_format not in SUPPORTED_FORMATS:
            raise ExtractionError(
                code="unsupported_file_type",
                detail=f"{image_format} images are not supported",
            )
        if min(width, height) < MIN_DIMENSION_PX:
            raise ExtractionError(
                code="no_readable_content",
                detail=(
                    f"The image is {width}x{height}, too small to hold readable "
                    "text"
                ),
            )

        return width, height, image_format


def _state_for(units: list[ExtractedUnit]) -> ProcessingState:
    """An image either reads or it does not; there is no partial page."""
    return ProcessingState.READY if units else ProcessingState.FAILED
