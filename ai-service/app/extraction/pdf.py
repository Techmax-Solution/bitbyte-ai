"""PDF extraction.

Reads text page by page, keeping the page number attached to every piece so
citations resolve to something the student can actually open.

Deliberately does NOT do OCR. A PDF of scanned images yields no text layer, and
this extractor reports those pages as unreadable rather than guessing. OCR is a
separate concern added later; silently returning nothing for a scanned page would
let a course map claim coverage it does not have.
"""

from __future__ import annotations

import io
import re
import unicodedata

import structlog
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.config import get_settings
from app.core.enums import MaterialType, ProcessingState
from app.extraction.base import (
    ExtractedUnit,
    ExtractionError,
    ExtractionResult,
)

logger = structlog.get_logger(__name__)

# A page with fewer than this many characters is treated as having no usable
# text. Slide-style PDFs can legitimately be terse, so this is deliberately low:
# the cost of wrongly discarding a real page is higher than carrying a thin one.
MIN_USABLE_CHARS = 20

# Below this ratio of alphabetic characters, the "text" is more likely to be
# extraction noise from a scan than real prose.
MIN_ALPHA_RATIO = 0.55

_WHITESPACE = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n{3,}")
# Common ligatures that PDF text layers emit as single codepoints.
_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi"}


# Invisible characters PDF text layers carry: zero-width space, zero-width
# non-joiner and joiner, byte-order mark, and soft hyphen. They render as
# nothing but break exact matching, so "inner<ZWSP>join" would never match a
# search for "innerjoin".
_INVISIBLE = re.compile("[​‌‍﻿­]")


def _normalise(raw: str) -> str:
    """Tidy extracted text without changing what it says.

    PDF text layers carry hyphenation at line breaks, ligature codepoints and
    invisible characters and ragged whitespace. Left alone these corrupt both
    search and citations: a
    reader searching for "classification" would miss "classi-\\nfication".
    """
    text = unicodedata.normalize("NFKC", raw)
    for ligature, replacement in _LIGATURES.items():
        text = text.replace(ligature, replacement)
    text = _INVISIBLE.sub("", text)
    # Rejoin words split across a line break by hyphenation.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = _WHITESPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def _alpha_ratio(text: str) -> float:
    """Share of non-space characters that are letters.

    Scanned-page noise tends to be punctuation and stray symbols, so a low ratio
    is a useful signal that the text layer is unreliable.
    """
    meaningful = [c for c in text if not c.isspace()]
    if not meaningful:
        return 0.0
    return sum(c.isalpha() for c in meaningful) / len(meaningful)


def score_confidence(text: str) -> float:
    """How much to trust this page's extracted text, from 0.0 to 1.0.

    Heuristic, and honest about being one. It cannot detect a scan that OCR
    already turned into plausible-looking wrong words; it detects pages whose
    text layer is obviously degraded. Real OCR confidence replaces this for
    image-based material.
    """
    if not text.strip():
        return 0.0

    confidence = 1.0

    ratio = _alpha_ratio(text)
    if ratio < MIN_ALPHA_RATIO:
        # Scale down proportionally rather than cliff-edging to zero.
        confidence *= max(0.1, ratio / MIN_ALPHA_RATIO)

    # Very short text gives the other signals little to work with, so trust it
    # slightly less. Kept mild and reserved for genuinely tiny fragments: slide
    # decks are legitimately terse, and penalising brevity as though it were bad
    # reading would bar clean slides from backing assessment.
    stripped = text.strip()
    if len(stripped) < MIN_USABLE_CHARS * 1.5:
        confidence *= 0.85

    # A high proportion of single characters separated by spaces ("T h i s")
    # is a classic broken-text-layer signature.
    tokens = stripped.split()
    if len(tokens) > 10:
        singles = sum(1 for t in tokens if len(t) == 1 and t.isalpha())
        if singles / len(tokens) > 0.3:
            confidence *= 0.4

    return round(min(1.0, max(0.0, confidence)), 3)


def _detect_heading(text: str) -> str | None:
    """Best-effort section label for a page.

    Uses the first non-trivial line when it looks like a heading: short, and not
    ending in sentence punctuation. Wrong sometimes, which is why it is metadata
    rather than something the citation depends on.
    """
    for line in text.split("\n"):
        candidate = line.strip()
        if len(candidate) < 3:
            continue
        if len(candidate) <= 80 and not candidate.endswith((".", ",", ";", ":")):
            return candidate
        return None
    return None


class PdfExtractor:
    """Extracts text from PDFs one page at a time."""

    def supports(self, material_type: MaterialType) -> bool:
        return material_type in {MaterialType.PDF, MaterialType.COURSE_OUTLINE,
                                 MaterialType.PAST_QUESTIONS}

    def extract(self, data: bytes) -> ExtractionResult:
        """Read every page, or explain precisely why the file cannot be read.

        Raises ExtractionError for whole-file problems (encrypted, corrupt,
        no pages). Individual unreadable pages are recorded in the result
        instead, because the rest of the document is still useful.
        """
        reader = self._open(data)
        units: list[ExtractedUnit] = []
        unreadable: list[int] = []

        for index, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ""
            except Exception:  # noqa: BLE001 - one bad page must not fail the file
                logger.warning("pdf.page_extract_failed", page=index)
                unreadable.append(index)
                continue

            text = _normalise(raw)
            if len(text) < MIN_USABLE_CHARS:
                # Almost certainly a scanned or image-only page. Recorded as a
                # gap rather than dropped silently.
                unreadable.append(index)
                continue

            units.append(
                ExtractedUnit(
                    page_or_slide=index,
                    text=text,
                    confidence=score_confidence(text),
                    section=_detect_heading(text),
                    metadata={"char_count": len(text)},
                )
            )

        total = len(reader.pages)
        result = ExtractionResult(
            material_type=MaterialType.PDF,
            units=units,
            total_pages=total,
            unreadable_pages=unreadable,
            is_large=total > get_settings().large_document_warning_pages,
        )

        if result.state is ProcessingState.FAILED:
            # Nothing readable anywhere: almost always a scan-only document.
            raise ExtractionError(
                code="no_readable_text",
                detail=f"No extractable text across {total} page(s)",
            )

        logger.info(
            "pdf.extracted",
            pages=total,
            readable=len(units),
            unreadable=len(unreadable),
            state=result.state.value,
        )
        return result

    def _open(self, data: bytes) -> PdfReader:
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
            reader = PdfReader(io.BytesIO(data))
        except PdfReadError as exc:
            raise ExtractionError(
                code="corrupt_pdf", detail=type(exc).__name__
            ) from exc
        except Exception as exc:  # noqa: BLE001 - unknown parse failures
            raise ExtractionError(
                code="unreadable_pdf", detail=type(exc).__name__
            ) from exc

        if reader.is_encrypted:
            # Some PDFs are encrypted with an empty owner password and can be
            # opened; a real user password cannot be guessed and must not be.
            try:
                if reader.decrypt("") == 0:
                    raise ExtractionError(code="password_protected_pdf")
            except ExtractionError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ExtractionError(
                    code="password_protected_pdf", detail=type(exc).__name__
                ) from exc

        page_count = len(reader.pages)
        if page_count == 0:
            raise ExtractionError(code="empty_pdf", detail="Document has no pages")

        # Checked before any text is read, so a 900-page textbook is rejected in
        # milliseconds rather than after parsing every page.
        if page_count > settings.max_pages:
            raise ExtractionError(
                code="document_too_long",
                detail=(
                    f"{page_count} pages exceeds the {settings.max_pages}-page "
                    "limit; upload the chapters this course covers"
                ),
            )

        return reader
