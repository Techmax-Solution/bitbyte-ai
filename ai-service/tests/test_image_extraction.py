"""Image extraction tests.

An image has no text layer, so OCR is the only path. A fake provider is used
throughout: tests must not depend on credentials or cost money.
"""

import io

import pytest

from app.core.enums import MaterialType, ProcessingState
from app.extraction.base import ExtractionError
from app.extraction.image import ImageExtractor
from app.providers.ocr import OcrPage, OcrResult, OcrUnavailable


def make_image(width: int = 1200, height: int = 900, fmt: str = "PNG") -> bytes:
    """A real encoded image, since the failures that matter come from Pillow."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    # Inset proportionally so the helper also works for very small images.
    inset = max(2, min(width, height) // 10)
    draw.rectangle(
        [inset, inset, width - inset, height - inset], outline="black", width=2
    )
    draw.text((inset * 2, inset * 2), "Inner Join returns matching rows", fill="black")

    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


class FakeOcr:
    def __init__(self, text: str = "", confidence: float = 0.95, configured=True):
        self._text = text
        self._confidence = confidence
        self._configured = configured
        self.calls = 0

    @property
    def is_configured(self) -> bool:
        return self._configured

    def read(self, data: bytes) -> OcrResult:
        self.calls += 1
        return OcrResult(
            pages=[
                OcrPage(
                    page_number=1,
                    text=self._text,
                    confidence=self._confidence,
                    word_count=len(self._text.split()),
                )
            ],
            engine="fake",
        )


class BrokenOcr:
    @property
    def is_configured(self) -> bool:
        return True

    def read(self, data: bytes) -> OcrResult:
        raise OcrUnavailable("service unreachable")


# --- reading an image -----------------------------------------------------------


def test_readable_image_produces_one_unit() -> None:
    ocr = FakeOcr("Inner Join returns only rows with a match in both relations.")
    result = ImageExtractor(ocr=ocr).extract(make_image())

    assert result.state is ProcessingState.READY
    assert len(result.units) == 1
    assert "Inner Join" in result.units[0].text


def test_image_unit_locates_as_image_one() -> None:
    """An image is a single locatable thing, cited as image 1."""
    ocr = FakeOcr("Some readable text from a whiteboard photograph.")
    result = ImageExtractor(ocr=ocr).extract(make_image())

    assert result.units[0].page_or_slide == 1
    assert result.material_type is MaterialType.IMAGE


def test_image_text_is_marked_as_ocr_derived() -> None:
    """Text read off a picture must stay distinguishable from authored text."""
    ocr = FakeOcr("Readable text recovered from the image.")
    result = ImageExtractor(ocr=ocr).extract(make_image())

    assert result.units[0].metadata["from_ocr"] is True
    assert result.units[0].metadata["ocr_engine"] == "fake"


def test_ocr_confidence_is_carried_through() -> None:
    ocr = FakeOcr("Readable text recovered from the image.", confidence=0.72)
    result = ImageExtractor(ocr=ocr).extract(make_image())

    assert result.units[0].confidence == 0.72


def test_image_dimensions_are_recorded() -> None:
    ocr = FakeOcr("Readable text recovered from the image.")
    result = ImageExtractor(ocr=ocr).extract(make_image(1400, 1000))

    assert result.units[0].metadata["image_width"] == 1400
    assert result.units[0].metadata["image_height"] == 1000


def test_raw_and_normalised_text_are_both_kept() -> None:
    ocr = FakeOcr("Readable   text  with   ragged spacing.")
    result = ImageExtractor(ocr=ocr).extract(make_image())

    assert result.units[0].raw_text
    assert result.units[0].text != result.units[0].raw_text


# --- quality warnings -----------------------------------------------------------


def test_low_confidence_is_warned_about_not_hidden() -> None:
    ocr = FakeOcr("Barely readable text from a poor photograph.", confidence=0.35)
    result = ImageExtractor(ocr=ocr).extract(make_image())

    assert "low_ocr_confidence" in result.units[0].metadata["warnings"]


def test_low_resolution_is_warned_about() -> None:
    """A small photograph OCRs poorly, and the student can usually retake it."""
    ocr = FakeOcr("Readable text recovered from the image.")
    result = ImageExtractor(ocr=ocr).extract(make_image(400, 300))

    assert "low_resolution" in result.units[0].metadata["warnings"]


def test_good_image_carries_no_warnings() -> None:
    ocr = FakeOcr("Clear readable text from a good photograph.", confidence=0.98)
    result = ImageExtractor(ocr=ocr).extract(make_image(1600, 1200))

    assert result.units[0].metadata["warnings"] == []


# --- honest failure -------------------------------------------------------------


def test_image_with_no_recoverable_text_fails_clearly() -> None:
    """A photograph or diagram must say so rather than return empty success."""
    ocr = FakeOcr("")

    with pytest.raises(ExtractionError) as exc:
        ImageExtractor(ocr=ocr).extract(make_image())

    assert exc.value.code == "no_readable_content"


def test_corrupt_image_is_refused() -> None:
    with pytest.raises(ExtractionError) as exc:
        ImageExtractor(ocr=FakeOcr("text")).extract(b"not an image at all")

    assert exc.value.code == "file_corrupted"


def test_empty_bytes_are_refused() -> None:
    with pytest.raises(ExtractionError) as exc:
        ImageExtractor(ocr=FakeOcr("text")).extract(b"")

    assert exc.value.code == "empty_file"


def test_tiny_image_is_refused_without_calling_ocr() -> None:
    """An icon holds no readable material, so OCR would only waste a call."""
    ocr = FakeOcr("text")

    with pytest.raises(ExtractionError) as exc:
        ImageExtractor(ocr=ocr).extract(make_image(50, 50))

    assert exc.value.code == "no_readable_content"
    assert ocr.calls == 0


def test_unconfigured_ocr_fails_with_a_clear_reason() -> None:
    ocr = FakeOcr("text", configured=False)

    with pytest.raises(ExtractionError) as exc:
        ImageExtractor(ocr=ocr).extract(make_image())

    assert exc.value.code == "ocr_not_configured"


def test_ocr_outage_is_reported_as_a_transient_failure() -> None:
    with pytest.raises(ExtractionError) as exc:
        ImageExtractor(ocr=BrokenOcr()).extract(make_image())

    assert exc.value.code == "ocr_failed"


# --- type inspection ------------------------------------------------------------


def test_format_is_read_from_the_bytes_not_the_extension() -> None:
    """The declared type is user-supplied and may be wrong or misleading."""
    ocr = FakeOcr("Readable text recovered from the image.")
    result = ImageExtractor(ocr=ocr).extract(make_image(fmt="JPEG"))

    assert result.units[0].metadata["image_format"] == "JPEG"


def test_extractor_supports_only_images() -> None:
    extractor = ImageExtractor(ocr=FakeOcr("text"))

    assert extractor.supports(MaterialType.IMAGE)
    assert not extractor.supports(MaterialType.PDF)
    assert not extractor.supports(MaterialType.PPTX)
