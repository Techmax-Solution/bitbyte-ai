"""What a topic asks of the student, and what it is made of."""

from __future__ import annotations

import re

import structlog

from app.course_intelligence.injection import looks_like_instruction
from app.course_intelligence.schemas import (
    ImportantConcept,
    LearningObjective,
    SourceReference,
)
from app.documents.source_units import SourceUnit

logger = structlog.get_logger(__name__)

MIN_OBJECTIVE_WORDS = 3
MAX_OBJECTIVE_CHARS = 200

# Headings whose bullets are objectives rather than topics.
_OBJECTIVE_HEADINGS = re.compile(
    r"\b(?:learning\s+)?(?:objectives?|outcomes?|aims?|goals?)\b", re.IGNORECASE
)

# The objective is whatever follows it.
_OBJECTIVE_CUE = re.compile(
    r"\b(?:"
    r"be\s+able\s+to"
    r"|will\s+be\s+able\s+to"
    r"|should\s+be\s+able\s+to"
    r"|you\s+will\s+learn\s+(?:how\s+)?to"
    r"|aims?\s+to\s+(?:teach\s+you\s+to|enable\s+you\s+to)"
    r"|enables?\s+you\s+to"
    r")\s+",
    re.IGNORECASE,
)

# Narrow: a wrong concept becomes a flashcard about something that is not one.
_DEFINED_TERM = re.compile(
    r"(?:^|(?<=[.;!?])\s)\s*(?:the\s+|an?\s+)?"
    r"(?P<term>[A-Za-z][\w'-]*(?:\s+[\w'-]+){0,3}?)\s+"
    r"(?:is|are)\s+(?:defined\s+as|known\s+as|called|termed)\b"
    r"|(?:^|(?<=[.;!?])\s)\s*(?:the\s+|an?\s+)?"
    r"(?P<abbrev>[A-Za-z][\w'-]*(?:\s+[\w'-]+){0,3}?)\s+stands\s+for\b"
    r"|(?:^|(?<=[.;!?])\s)\s*(?:the\s+|an?\s+)?"
    r"(?P<referent>[A-Za-z][\w'-]*(?:\s+[\w'-]+){0,3}?)\s+refers\s+to\b",
    re.IGNORECASE,
)

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_BULLET_LINE = re.compile(r"^\s*(?:[-•*‣◦▪·]|\d+[.)])\s+(?P<text>\S.*)$")
_TRAILING = re.compile(r"[\s.;,:]+$")


def _reference(unit: SourceUnit, excerpt: str) -> SourceReference:
    text = " ".join(excerpt.split())
    return SourceReference(
        material_uuid=unit.material_uuid,
        source_unit_uuids=[unit.uuid],
        locator=unit.citation(),
        heading_path=unit.heading_path or unit.heading,
        material_type=unit.material_type.value,
        reliability=unit.reliability().value,
        excerpt=text[:237] + "..." if len(text) > 240 else text,
    )


def _usable(text: str) -> bool:
    """Whether a fragment is a statement rather than a scrap or an instruction."""
    stripped = text.strip()
    if len(stripped) > MAX_OBJECTIVE_CHARS:
        return False
    if len(stripped.split()) < MIN_OBJECTIVE_WORDS:
        return False
    # Document text is data, so a command-shaped objective is dropped.
    return not looks_like_instruction(stripped)


def extract_objectives(units: list[SourceUnit]) -> list[LearningObjective]:
    """Lift stated learning objectives from a topic's material."""
    found: list[LearningObjective] = []
    seen: set[str] = set()

    def add(text: str, unit: SourceUnit) -> None:
        cleaned = _TRAILING.sub("", " ".join(text.split()))
        if not _usable(cleaned) or cleaned.casefold() in seen:
            return
        seen.add(cleaned.casefold())
        found.append(
            LearningObjective(
                text=cleaned,
                is_ai_inferred=False,
                source_refs=[_reference(unit, cleaned)],
            )
        )

    for unit in units:
        under_objectives_heading = bool(
            _OBJECTIVE_HEADINGS.search(unit.heading or "")
            or _OBJECTIVE_HEADINGS.search(unit.heading_path or "")
        )

        for line in unit.normalized_text.split("\n"):
            bullet = _BULLET_LINE.match(line)
            if bullet and under_objectives_heading:
                add(bullet.group("text"), unit)
                continue

            for sentence in _SENTENCE.split(line):
                cue = _OBJECTIVE_CUE.search(sentence)
                if cue is not None:
                    add(sentence[cue.end() :], unit)

    return found


def extract_concepts(units: list[SourceUnit]) -> list[ImportantConcept]:
    """Collect the named ideas a topic's material defines."""
    found: list[ImportantConcept] = []
    seen: set[str] = set()

    for unit in units:
        for match in _DEFINED_TERM.finditer(unit.normalized_text):
            term = (
                match.group("term")
                or match.group("abbrev")
                or match.group("referent")
                or ""
            ).strip()
            key = term.casefold()
            if not term or key in seen or len(term.split()) > 4:
                continue
            if looks_like_instruction(term):
                continue

            seen.add(key)
            found.append(
                ImportantConcept(
                    name=term,
                    is_ai_inferred=False,
                    source_refs=[
                        _reference(
                            unit,
                            unit.normalized_text[
                                match.start() : match.start() + 240
                            ],
                        )
                    ],
                )
            )

    return found
