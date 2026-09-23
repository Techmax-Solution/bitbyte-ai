"""Course outline parsing.

A syllabus declares what a course *covers*. That is the only place scope can
come from, which makes this the highest-value parser in the phase and the one
most exposed to the variety of real documents.

It is deliberately a parser and nothing more. It emits strings that appear in
the file and no others, so a bulleted list of four operations yields four topics
while a bare heading yields one. There is no step at which a topic could be
invented, which is what makes the sparse-content acceptance tests hold by
construction rather than by tuning.

Two shapes cover most real syllabi:

    Arithmetic Operations          a heading with bulleted children
    - Addition
    - Subtraction

    Week | Topic                   a schedule table
    1    | Addition
    2    | Subtraction
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from uuid import UUID

import structlog

from app.core.enums import MaterialType
from app.course_intelligence.vocabulary import merge_key, strip_label
from app.documents.source_units import ContentType, SourceUnit

logger = structlog.get_logger(__name__)

# A line that carries a list marker. Broader than the extraction-layer version
# because syllabi number things in more ways than documents bullet them:
# "1.", "1.1", "a)", "iv." and the usual dashes all appear.
_MARKER = re.compile(
    r"^(?P<indent>\s*)"
    r"(?P<marker>"
    r"[-•*‣◦▪·]"
    r"|\d+(?:\.\d+)*[.)]?"
    r"|[a-z][.)]"
    r"|[ivxlc]+[.)]"
    r")\s+(?P<text>\S.*)$",
    re.IGNORECASE,
)

# A heading introducing a week or module. Captured so the label can be kept as
# the module name while the topic keeps its own title.
_SECTION_LABEL = re.compile(
    r"^\s*(?P<kind>module|unit|week|part|chapter|section|lecture)\s*"
    r"(?P<number>[\dIVXLC]+)\s*[:.\-–—)]*\s*(?P<rest>.*)$",
    re.IGNORECASE,
)

# Structural furniture that names a part of the document rather than a topic.
# These appear in almost every syllabus and are never course content.
_BOILERPLATE = frozenset(
    {
        # Document structure
        "contents",
        "table of contents",
        "outline",
        "course outline",
        "syllabus",
        "overview",
        "agenda",
        "schedule",
        "timetable",
        "appendix",
        "notes",
        # Pedagogical furniture: a section *about* the course rather than a
        # part of its subject matter.
        "objectives",
        "learning objectives",
        "learning outcomes",
        "outcomes",
        "aims",
        "summary",
        "recap",
        "conclusion",
        "references",
        "bibliography",
        "reading",
        "readings",
        "further reading",
        "prerequisite",
        "prerequisites",
        "textbook",
        "textbooks",
        "resources",
        "acknowledgements",
        # Administration
        "assessment",
        "assessments",
        "grading",
        "marks",
        "marking",
        "policy",
        "policies",
        "office hours",
        "contact",
        # Slide / document chrome that is never curriculum
        "thank you",
        "thanks",
        "questions for discussion",
        "discussion questions",
        "any questions",
        "prepared by",
        "course title",
        "end of lecture",
        "end of class",
    }
)

# Document headers, lecturer chrome, and position labels that must not become
# CourseTopics. Exact-set boilerplate above covers bare section names; these
# catch phrased headers like "COURSE: DATA STRUCTURES" or "Prepared by …".
_METADATA_TITLE = re.compile(
    r"(?:"
    r"^course\s*:\s*.+"
    r"|^course\s+title\b"
    r"|^prepared\s+by\b"
    r"|^thank(?:s|\s+you)\b"
    r"|^questions?\s+for\s+discussion\b"
    r"|^discussion\s+questions?\b"
    r"|^any\s+questions\b"
    r"|^end\s+of\s+(?:lecture|class|session)\b"
    r"|^(?:lecture|slide|chapter|week|module|unit|part|section)\s+"
    r"[\dIVXLCDM]+\s*$"
    r"|^(?:lecture|slide)\s+[\dIVXLCDM]+\s*[:.\-–—)]*\s*$"
    r"|^\d{1,2}[./\-]\d{1,2}(?:[./\-]\d{2,4})?\s*$"
    r"|^(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}"
    r"(?:,?\s+\d{2,4})?\s*$"
    r")",
    re.IGNORECASE,
)

# "COURSE: DATA STRUCTURES LECTURE I" — a course banner glued to a lecture label.
_COURSE_LECTURE_BANNER = re.compile(
    r"\bcourse\b.{0,40}\blecture\s+[\dIVXLCDM]+\b"
    r"|\blecture\s+[\dIVXLCDM]+\b.{0,40}\bcourse\b",
    re.IGNORECASE,
)

# Longest a line can be and still plausibly name a topic. Beyond this it is
# prose that happens to start with a dash.
MAX_TITLE_CHARS = 90
MAX_TITLE_TOKENS = 10


@dataclass
class ScopeItem:
    """One topic the outline declares, with where it was found.

    `depth` records nesting so subtopics can be rebuilt; `parent_path` carries
    the headings above it so "Addition" under "Arithmetic Operations" keeps its
    context.
    """

    title: str
    depth: int = 0
    ordinal: int = 0
    parent_path: list[str] = field(default_factory=list)
    module_label: str | None = None
    source_unit_uuid: UUID | None = None
    material_uuid: UUID | None = None
    locator: str = ""
    evidence_fingerprint: str = ""

    @property
    def key(self) -> str:
        return merge_key(self.title)

    @property
    def heading_path(self) -> str | None:
        return " > ".join(self.parent_path) if self.parent_path else None


def is_boilerplate(title: str) -> bool:
    """Whether a line names part of the document rather than course content."""
    key = merge_key(title)
    if not key or key in _BOILERPLATE:
        return True
    # A bare "Week 3" with nothing after it is a position, not a topic.
    return not strip_label(title).strip()


def looks_like_document_metadata(title: str) -> bool:
    """Whether a line is slide/document chrome rather than curriculum.

    Course banners, lecture numbers, lecturer credits and dates must never
    become CourseTopics. Real curriculum phrases such as "Overview of data
    structures" remain acceptable: they are longer subject titles, not chrome.
    """
    text = " ".join(title.strip().split())
    if not text:
        return True
    if _METADATA_TITLE.match(text):
        return True
    if _COURSE_LECTURE_BANNER.search(text):
        return True
    # After stripping position labels, nothing subject-like remains.
    stripped = strip_label(text).strip()
    if not stripped:
        return True
    return False


def is_low_information_text(text: str) -> bool:
    """Whether chunk/body text is too thin to support teaching or grounding.

    Used by lesson evidence ranking so header-only chunks stay available for
    provenance but are not selected as primary teaching evidence.
    """
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return True
    if looks_like_document_metadata(cleaned):
        return True
    if is_boilerplate(cleaned):
        return True
    # Very short lines with no teaching verbs are usually titles or footers.
    if len(cleaned) < 40 and not any(
        marker in cleaned.lower()
        for marker in (
            " is ",
            " are ",
            " means ",
            " because ",
            " for example",
            " such as ",
            " includes ",
            " consists ",
        )
    ):
        return True
    return False


def is_plausible_title(title: str) -> bool:
    """Whether a line could be a topic name rather than prose.

    Shape only. A sentence is not a topic, and neither is a paragraph that
    happens to be short.
    """
    text = title.strip()
    if not text or len(text) > MAX_TITLE_CHARS:
        return False
    if len(text.split()) > MAX_TITLE_TOKENS:
        return False
    # Sentence-final punctuation means prose. A trailing colon is fine, since
    # syllabi write "Topics:" as a heading.
    if text.endswith((".", "!", "?", ";")):
        return False
    return any(character.isalpha() for character in text)


def evidence_fingerprint(unit: SourceUnit) -> str:
    """A stable identifier for a source unit across reprocessing.

    Source unit UUIDs are regenerated on every extraction run, so they cannot
    link a topic to its evidence once a material is reprocessed. Material plus
    locator survives, because it describes a place in the document rather than
    an object in this run.
    """
    return f"{unit.material_uuid}:{unit.locator_type.value}:{unit.locator_value}"


def _split_table_rows(text: str) -> list[list[str]]:
    """Cells from a pipe-delimited table, as the extractors write them."""
    rows = []
    for line in text.split("\n"):
        if line.count("|") >= 1:
            rows.append([cell.strip() for cell in line.split("|")])
    return rows


def _parse_schedule_table(unit: SourceUnit, ordinal_start: int) -> list[ScopeItem]:
    """Topics from a week/topic schedule table.

    Syllabi use these constantly, and they are unambiguous: one column holds a
    position, another holds the topic. The topic column is taken as the longest
    cell that looks like a title, which avoids guessing at header names.
    """
    rows = _split_table_rows(unit.normalized_text)
    if len(rows) < 2:
        return []

    items: list[ScopeItem] = []
    ordinal = ordinal_start

    for cells in rows:
        candidates = [
            cell
            for cell in cells
            if is_plausible_title(cell) and not is_boilerplate(cell)
        ]
        if not candidates:
            continue
        # The topic is the most substantial cell; a week number is short and
        # numeric, so it loses on length.
        title = max(candidates, key=len)
        if not any(c.isalpha() for c in title):
            continue

        items.append(
            ScopeItem(
                title=title,
                depth=1,
                ordinal=ordinal,
                parent_path=[unit.heading] if unit.heading else [],
                source_unit_uuid=unit.uuid,
                material_uuid=unit.material_uuid,
                locator=unit.citation(),
                evidence_fingerprint=evidence_fingerprint(unit),
            )
        )
        ordinal += 1

    # A table of one row is more likely a layout artefact than a schedule.
    return items if len(items) > 1 else []


def _parse_lines(unit: SourceUnit, ordinal_start: int) -> list[ScopeItem]:
    """Topics from headings and list markers in one source unit."""
    items: list[ScopeItem] = []
    heading_stack: list[tuple[int, str]] = []
    ordinal = ordinal_start

    # The unit's own heading is the outermost context for everything in it.
    if unit.heading and not is_boilerplate(unit.heading):
        heading_stack.append((-1, unit.heading))

    current_module: str | None = None

    for raw_line in unit.normalized_text.split("\n"):
        line = raw_line.rstrip()
        if not line.strip():
            continue

        marker = _MARKER.match(line)
        if marker:
            text = marker.group("text").strip()
            indent = len(marker.group("indent"))
            if not is_plausible_title(text) or is_boilerplate(text):
                continue

            items.append(
                ScopeItem(
                    title=strip_label(text) or text,
                    depth=len(heading_stack) + (1 if indent else 0),
                    ordinal=ordinal,
                    parent_path=[title for _, title in heading_stack],
                    module_label=current_module,
                    source_unit_uuid=unit.uuid,
                    material_uuid=unit.material_uuid,
                    locator=unit.citation(),
                    evidence_fingerprint=evidence_fingerprint(unit),
                )
            )
            ordinal += 1
            continue

        # Not a marker. A short, non-sentence line is a heading that gives
        # context to the markers beneath it.
        if is_plausible_title(line) and not is_boilerplate(line):
            section = _SECTION_LABEL.match(line)
            if section:
                current_module = line.strip()
                rest = section.group("rest").strip()
                if not rest:
                    continue
                line = rest

            indent = len(line) - len(line.lstrip())
            while heading_stack and heading_stack[-1][0] >= indent:
                heading_stack.pop()

            title = line.strip()
            # A heading is itself a declared topic, not only context for the
            # lines beneath it. A syllabus reading only "Arithmetic Operations"
            # declares that one topic; dropping it would lose the scope
            # entirely, while expanding it into assumed operations would invent
            # content the document does not contain.
            items.append(
                ScopeItem(
                    title=strip_label(title) or title,
                    depth=len(heading_stack),
                    ordinal=ordinal,
                    parent_path=[existing for _, existing in heading_stack],
                    module_label=current_module,
                    source_unit_uuid=unit.uuid,
                    material_uuid=unit.material_uuid,
                    locator=unit.citation(),
                    evidence_fingerprint=evidence_fingerprint(unit),
                )
            )
            ordinal += 1
            heading_stack.append((indent, title))

    return items


def parse_outline(units: list[SourceUnit]) -> list[ScopeItem]:
    """Extract declared topics from a course outline's source units.

    Returns an empty list when nothing parses, which the caller must treat as a
    signal rather than as "the course covers nothing". A syllabus that yields no
    items is usually a two-column PDF that extracted badly, and silently
    producing no scope would hide that.
    """
    outline_units = [
        unit for unit in units if unit.material_type is MaterialType.COURSE_OUTLINE
    ]
    if not outline_units:
        return []

    items: list[ScopeItem] = []
    for unit in sorted(outline_units, key=lambda u: u.sequence):
        if unit.content_type is ContentType.TABLE:
            found = _parse_schedule_table(unit, len(items))
            if found:
                items.extend(found)
                continue
        items.extend(_parse_lines(unit, len(items)))

    deduped = _dedupe(items)
    logger.info(
        "outline.parsed",
        units=len(outline_units),
        items=len(deduped),
        # A parsed outline with no items is worth noticing: it usually means
        # the syllabus extracted badly rather than that it declares nothing.
        empty=not deduped,
    )
    return deduped


def _dedupe(items: list[ScopeItem]) -> list[ScopeItem]:
    """Collapse repeated declarations, keeping the first and shallowest.

    A syllabus commonly lists a topic in both a contents page and a weekly
    breakdown. That is one declaration, not two.
    """
    seen: dict[str, ScopeItem] = {}
    for item in items:
        existing = seen.get(item.key)
        if existing is None or item.depth < existing.depth:
            seen[item.key] = item
    return sorted(seen.values(), key=lambda item: item.ordinal)
