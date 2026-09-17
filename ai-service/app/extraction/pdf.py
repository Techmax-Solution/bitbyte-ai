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
from app.providers.ocr import OcrProvider, OcrUnavailable, get_ocr_provider

logger = structlog.get_logger(__name__)

# A page with fewer than this many characters is treated as having no usable
# text. Deliberately low: a slide-style PDF page reading only "Addition / 1 + 1
# = 2" is a legitimate teaching page at 19 characters, and discarding it would
# lose real course content. The cost of carrying a thin page is far lower than
# the cost of dropping one.
MIN_USABLE_CHARS = 12

# Below this ratio of alphabetic characters, the "text" is more likely to be
# extraction noise from a scan than real prose.
MIN_ALPHA_RATIO = 0.55

# How many lines from the top of a page to consider when looking for a
# heading: deep enough to clear a running header and a section label,
# shallow enough not to pull a phrase out of the body text.
MAX_HEADING_SCAN_LINES = 6

# Share of pages a line must appear on to count as running boilerplate.
REPEAT_RATIO = 0.6

# Below this page count, repetition is not evidence of a header.
MIN_PAGES_FOR_REPEAT_DETECTION = 3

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

    PDF text layers carry hyphenation at line breaks, ligature codepoints,
    invisible characters and ragged whitespace. Left alone these corrupt both
    search and citations: a reader searching for "classification" would miss
    "classi-\\nfication".

    Unicode form is normalised to NFKC so text that looks identical also hashes
    identically. Word and PDF exporters disagree about whether an accented
    letter is one codepoint or a letter plus a combining mark, and without this
    the same paragraph uploaded twice produces two different content hashes, so
    duplicate detection silently fails.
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


def _detect_heading(
    text: str, boilerplate: frozenset[str] | None = None
) -> str | None:
    """Best-effort section label for a page.

    Takes the first short line that is not running boilerplate and does not read
    like prose. Wrong sometimes, which is why it is metadata rather than
    something the citation depends on.

    `boilerplate` holds lines that repeat across the document. Skipping them is
    what stops a professionally formatted PDF reporting its running header as
    the title of every page.
    """
    boilerplate = boilerplate or frozenset()

    for line in text.split("\n")[:MAX_HEADING_SCAN_LINES]:
        candidate = line.strip()
        if len(candidate) < 3:
            continue
        if _repeat_key(candidate) in boilerplate:
            continue
        if len(candidate) > 80 or candidate.endswith((".", ",", ";", ":")):
            # Prose has started, so this page carries no heading.
            return None
        return candidate
    return None


def _repeat_key(line: str) -> str:
    """Key for spotting a line that repeats across pages.

    Digits are stripped so "... | Product Vision 2" and "... 3" compare equal,
    since a running header usually differs only by its page number.
    """
    return re.sub(r"\d+", "", line).strip().lower()


def find_boilerplate(page_texts: list[str]) -> frozenset[str]:
    """Lines near the top of most pages: running headers and footers.

    Derived from the document itself rather than matched against known
    templates, so it works on any layout without assuming anything about it.
    """
    if len(page_texts) < MIN_PAGES_FOR_REPEAT_DETECTION:
        return frozenset()

    counts: dict[str, int] = {}
    for text in page_texts:
        seen = set()
        for line in text.split("\n")[:MAX_HEADING_SCAN_LINES]:
            key = _repeat_key(line)
            if len(key) >= 3 and key not in seen:
                seen.add(key)
                counts[key] = counts.get(key, 0) + 1

    threshold = max(2, int(len(page_texts) * REPEAT_RATIO))
    return frozenset(key for key, count in counts.items() if count >= threshold)


# Content-stream operators that draw something. A stream holding only setup
# operators - a transform, a font selection, an empty text block - renders a
# blank page, so their presence is not evidence that anything is there.
_DRAWING_OPERATORS = (
    b" re",   # rectangle
    b" l\n",  # line to
    b" c\n",  # curve
    b" m\n",  # move + path
    b"Do",    # draw an XObject (image or form)
    b"Tj",    # show text
    b"TJ",    # show text with positioning
    b"sh",    # shading
)


def _count_images(page) -> int:
    """How many image XObjects a page carries.

    Counted even when the page extracted text successfully, because a page can
    read as a complete success while its diagram - often the actual point of the
    page - is invisible to text extraction. Recording this is what lets the
    system be honest about the limits of what it read.
    """
    try:
        xobjects = (page.get("/Resources") or {}).get("/XObject")
        if not xobjects:
            return 0
        return sum(
            1
            for name in xobjects.get_object()
            if xobjects.get_object()[name].get_object().get("/Subtype") == "/Image"
        )
    except Exception:  # noqa: BLE001 - a probe must never fail extraction
        return 0


def _page_render_kind(page) -> str:
    """How a page renders, when it yields no extractable text.

    Three very different problems look identical from the text layer:

    - "blank": nothing is drawn at all. Usually a broken export. OCR would
      recover nothing, so the fix is to re-export the file.
    - "image": the page is a photograph or scan. OCR can recover the text.
    - "vector_text": the characters were converted to outlines, typically by a
      virtual printer. A human sees words, but the file contains no characters
      at all - only line and curve commands. OCR can still read it, because it
      renders as a picture of text.
    """
    try:
        resources = page.get("/Resources") or {}
        xobjects = resources.get("/XObject")
        if xobjects and len(xobjects.get_object()) > 0:
            return "image"

        contents = page.get("/Contents")
        if contents is None:
            return "blank"
        streams = contents.get_object()
        if not isinstance(streams, list):
            streams = [streams]

        data = b"".join(st.get_object().get_data() for st in streams)
        if not any(op in data for op in _DRAWING_OPERATORS):
            return "blank"

        # Path-drawing commands with no text operators anywhere: the glyphs were
        # converted to outlines rather than kept as characters.
        has_paths = b" l\n" in data or b" c\n" in data
        has_text_ops = b"Tj" in data or b"TJ" in data
        if has_paths and not has_text_ops:
            return "vector_text"
        return "image"
    except Exception:  # noqa: BLE001 - a probe must never fail extraction
        # Assume something is there: a wrong guess costs only a vaguer message,
        # whereas guessing "blank" could hide a real page.
        return "image"


class PdfExtractor:
    """Extracts text from PDFs one page at a time.

    OCR runs only on pages that yield no text locally, and never on a document
    that read cleanly. Testing on real files showed local extraction is both
    free and higher-confidence than OCR wherever a text layer exists.
    """

    def __init__(self, ocr: OcrProvider | None = None) -> None:
        self._ocr = ocr

    @property
    def ocr(self) -> OcrProvider:
        # Resolved lazily so constructing an extractor never touches config.
        if self._ocr is None:
            self._ocr = get_ocr_provider()
        return self._ocr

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
        reasons: dict[int, str] = {}
        render_kinds: list[str] = []
        ocr_confidences: dict[int, float] = {}

        # First pass: read every page. Headings are assigned afterwards, because
        # recognising a running header needs the whole document - a line is only
        # boilerplate if it repeats, which cannot be known from one page.
        pages: list[tuple[int, str]] = []
        for index, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ""
            except Exception:  # noqa: BLE001 - one bad page must not fail the file
                logger.warning("pdf.page_extract_failed", page=index)
                unreadable.append(index)
                reasons[index] = "the page could not be parsed"
                continue

            text = _normalise(raw)
            if len(text) < MIN_USABLE_CHARS:
                kind = _page_render_kind(page)
                render_kinds.append(kind)
                # Almost certainly a scanned or image-only page. Recorded as a
                # gap rather than dropped silently.
                unreadable.append(index)
                reasons[index] = {
                    "blank": "the page is blank",
                    "vector_text": (
                        "the text was saved as shapes rather than characters"
                    ),
                    "image": "no text layer, likely a scan or image",
                }.get(kind, "no readable text")
                if text:
                    reasons[index] = "too little text to be usable"
                continue

            pages.append((index, text, _count_images(page), raw))

        # Recover unreadable pages with OCR before deciding anything. Only
        # pages that failed locally are sent, so a clean document costs nothing
        # and a mostly-clean one is charged for its few bad pages.
        if unreadable and get_settings().ocr_enabled:
            recovered = self._recover_with_ocr(data, unreadable, render_kinds)
            for index, (text, confidence) in sorted(recovered.items()):
                pages.append((index, text, 0, text))
                unreadable.remove(index)
                reasons.pop(index, None)
                ocr_confidences[index] = confidence
            pages.sort(key=lambda item: item[0])

        boilerplate = find_boilerplate([text for _, text, _, _ in pages])

        for index, text, image_count, raw in pages:
            units.append(
                ExtractedUnit(
                    page_or_slide=index,
                    text=text,
                    raw_text=raw,
                    # OCR reports its own calibrated confidence; the local
                    # heuristic cannot judge text it did not read.
                    confidence=ocr_confidences.get(index, score_confidence(text)),
                    section=_detect_heading(text, boilerplate),
                    metadata={
                        "char_count": len(text),
                        "image_count": image_count,
                        # A page carrying images may hold content that text
                        # extraction cannot see, so downstream can treat its
                        # coverage as incomplete rather than assuming the page
                        # was fully understood.
                        "has_unread_visuals": image_count > 0,
                        # Marked so downstream can tell text the lecturer wrote
                        # from text a machine read off a picture.
                        "from_ocr": index in ocr_confidences,
                    },
                )
            )

        total = len(reader.pages)
        result = ExtractionResult(
            material_type=MaterialType.PDF,
            units=units,
            total_pages=total,
            unreadable_pages=unreadable,
            gap_reasons=reasons,
            is_large=total > get_settings().large_document_warning_pages,
        )

        if result.state is ProcessingState.FAILED:
            dominant = (
                max(set(render_kinds), key=render_kinds.count)
                if render_kinds
                else "image"
            )
            if dominant == "vector_text":
                # A virtual printer converted every character into line and
                # curve commands. A human sees words; the file contains no
                # characters at all. OCR can read it, plain extraction cannot.
                raise ExtractionError(
                    code="text_saved_as_shapes",
                    detail=(
                        f"All {total} page(s) contain text saved as shapes "
                        "rather than characters, which usually means the file "
                        "was made with Print to PDF. Export it directly from "
                        "the original document instead."
                    ),
                )
            if dominant == "blank":
                # Every page is empty: not a scan, so OCR would recover nothing.
                # Usually a broken export, e.g. a failed "Print to PDF".
                raise ExtractionError(
                    code="blank_document",
                    detail=(
                        f"All {total} page(s) are blank - the file may have been "
                        "exported incorrectly. Try saving or exporting it again."
                    ),
                )
            raise ExtractionError(
                code="no_readable_text",
                detail=(
                    f"No extractable text across {total} page(s) - the document "
                    "appears to be scanned images rather than text."
                ),
            )

        logger.info(
            "pdf.extracted",
            pages=total,
            readable=len(units),
            unreadable=len(unreadable),
            state=result.state.value,
        )
        return result

    def _recover_with_ocr(
        self, data: bytes, unreadable: list[int], render_kinds: list[str]
    ) -> dict[int, tuple[str, float]]:
        """OCR the pages local extraction could not read.

        Returns only pages that actually produced text. A page OCR cannot read
        either - a photograph, a pure diagram - stays an honest gap rather than
        being filled with nothing.
        """
        # A blank page has nothing to read; sending it would only cost money.
        if render_kinds and all(kind == "blank" for kind in render_kinds):
            return {}
        if not self.ocr.is_configured:
            return {}

        try:
            result = self.ocr.read(data)
        except OcrUnavailable as exc:
            # OCR being down must not fail a document that partly extracted.
            logger.warning("pdf.ocr_unavailable", reason=str(exc))
            return {}

        recovered: dict[int, tuple[str, float]] = {}
        for index in unreadable:
            page = result.page(index)
            if page is None:
                continue
            text = _normalise(page.text)
            if len(text) >= MIN_USABLE_CHARS:
                recovered[index] = (text, round(page.confidence, 3))

        logger.info(
            "pdf.ocr_recovered", attempted=len(unreadable), recovered=len(recovered)
        )
        return recovered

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
