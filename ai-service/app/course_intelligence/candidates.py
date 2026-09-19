"""Topic candidate harvesting."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from uuid import UUID

import structlog

from app.core.enums import MaterialType
from app.course_intelligence.injection import describe, looks_like_instruction
from app.course_intelligence.outline import (
    ScopeItem,
    evidence_fingerprint,
    is_boilerplate,
    is_plausible_title,
)
from app.course_intelligence.vocabulary import merge_key
from app.documents.source_units import SourceUnit

logger = structlog.get_logger(__name__)


class TopicOrigin(str, Enum):
    """Where a candidate was found, in descending order of authority."""

    OUTLINE_HEADING = "outline_heading"
    OUTLINE_LIST_ITEM = "outline_list_item"
    MATERIAL_HEADING = "material_heading"
    GENERATED = "generated"


# Only a syllabus declares scope. A lecture heading is a weaker claim.
_OUTLINE_ORIGINS = frozenset(
    {TopicOrigin.OUTLINE_HEADING, TopicOrigin.OUTLINE_LIST_ITEM}
)

# Picks a display title when sources name the same topic differently.
_ORIGIN_RANK = {
    TopicOrigin.OUTLINE_HEADING: 3,
    TopicOrigin.OUTLINE_LIST_ITEM: 3,
    TopicOrigin.MATERIAL_HEADING: 2,
    TopicOrigin.GENERATED: 0,
}


@dataclass
class TopicEvidence:
    """One place a topic was found."""

    material_uuid: UUID
    source_unit_uuid: UUID
    material_type: MaterialType
    locator: str
    heading_path: str | None
    fingerprint: str
    reliability: str = "high"
    excerpt: str = ""


@dataclass
class TopicCandidate:
    """A topic the materials name, before scope or coverage is assessed."""

    title: str
    origin: TopicOrigin
    evidence: list[TopicEvidence] = field(default_factory=list)
    parent_path: list[str] = field(default_factory=list)
    depth: int = 0
    ordinal: int = 0
    module_label: str | None = None

    @property
    def key(self) -> str:
        return merge_key(self.title)

    @property
    def declared_by_outline(self) -> bool:
        """Whether a syllabus names this, which is what establishes scope."""
        return self.origin in _OUTLINE_ORIGINS or any(
            e.material_type is MaterialType.COURSE_OUTLINE for e in self.evidence
        )

    @property
    def fingerprints(self) -> set[str]:
        return {e.fingerprint for e in self.evidence}

    @property
    def material_uuids(self) -> set[UUID]:
        return {e.material_uuid for e in self.evidence}


def _evidence_from(unit: SourceUnit, excerpt: str = "") -> TopicEvidence:
    return TopicEvidence(
        material_uuid=unit.material_uuid,
        source_unit_uuid=unit.uuid,
        material_type=unit.material_type,
        locator=unit.citation(),
        heading_path=unit.heading_path,
        fingerprint=evidence_fingerprint(unit),
        reliability=unit.reliability().value,
        excerpt=excerpt or " ".join(unit.normalized_text.split())[:240],
    )


def is_grounded(title: str, units: list[SourceUnit]) -> bool:
    """Whether the title actually appears in the text of one of its sources."""
    key = merge_key(title)
    if not key:
        return False

    for unit in units:
        haystacks = (unit.normalized_text, unit.heading or "", unit.heading_path or "")
        if any(key in merge_key(text) for text in haystacks if text):
            return True
    return False


def _from_outline(items: list[ScopeItem], units_by_uuid: dict[UUID, SourceUnit]):
    """Turn parsed outline entries into candidates."""
    for item in items:
        unit = units_by_uuid.get(item.source_unit_uuid)
        if unit is None:
            continue

        origin = (
            TopicOrigin.OUTLINE_HEADING
            if item.depth <= 1
            else TopicOrigin.OUTLINE_LIST_ITEM
        )
        yield TopicCandidate(
            title=item.title,
            origin=origin,
            evidence=[_evidence_from(unit)],
            parent_path=list(item.parent_path),
            depth=item.depth,
            ordinal=item.ordinal,
            module_label=item.module_label,
        )


def _from_material_headings(units: list[SourceUnit]):
    """Turn document and slide headings into candidates."""
    for ordinal, unit in enumerate(sorted(units, key=lambda u: u.sequence)):
        if unit.material_type is MaterialType.COURSE_OUTLINE:
            continue

        path = (
            [part.strip() for part in unit.heading_path.split(" > ")]
            if unit.heading_path
            else ([unit.heading] if unit.heading else [])
        )
        for depth, title in enumerate(part for part in path if part):
            yield TopicCandidate(
                title=title,
                origin=TopicOrigin.MATERIAL_HEADING,
                evidence=[_evidence_from(unit)],
                parent_path=path[:depth],
                depth=depth,
                ordinal=ordinal,
            )


def _acceptable(candidate: TopicCandidate) -> tuple[bool, str]:
    """Whether a candidate may enter the map, and why not when it may not."""
    title = candidate.title
    if not is_plausible_title(title):
        return False, "implausible_title"
    if is_boilerplate(title):
        return False, "boilerplate"
    if looks_like_instruction(title):
        return False, describe(title) or "instruction_shaped_text"
    return True, ""


def _merge(candidates: list[TopicCandidate]) -> list[TopicCandidate]:
    """Combine candidates naming the same topic, keeping every source."""
    merged: dict[str, TopicCandidate] = {}

    for candidate in candidates:
        existing = merged.get(candidate.key)
        if existing is None:
            merged[candidate.key] = candidate
            continue

        known = existing.fingerprints
        existing.evidence.extend(
            e for e in candidate.evidence if e.fingerprint not in known
        )
        # A syllabus naming a topic outranks a slide that abbreviated it.
        if _ORIGIN_RANK[candidate.origin] > _ORIGIN_RANK[existing.origin]:
            existing.title = candidate.title
            existing.origin = candidate.origin
            existing.parent_path = list(candidate.parent_path)
            existing.depth = candidate.depth
        if candidate.module_label and not existing.module_label:
            existing.module_label = candidate.module_label

    return sorted(merged.values(), key=lambda c: (c.depth, c.ordinal))


def harvest_candidates(
    units: list[SourceUnit], outline_items: list[ScopeItem]
) -> tuple[list[TopicCandidate], list[str]]:
    """Collect every topic the materials name."""
    units_by_uuid = {unit.uuid: unit for unit in units}
    raw = [
        *_from_outline(outline_items, units_by_uuid),
        *_from_material_headings(units),
    ]

    accepted: list[TopicCandidate] = []
    rejections: list[str] = []

    for candidate in raw:
        allowed, reason = _acceptable(candidate)
        if not allowed:
            if reason not in {"implausible_title", "boilerplate"}:
                # Routine rejections are noisy; an instruction-shaped heading is not.
                rejections.append(reason)
            continue

        cited = [
            units_by_uuid[e.source_unit_uuid]
            for e in candidate.evidence
            if e.source_unit_uuid in units_by_uuid
        ]
        if not is_grounded(candidate.title, cited):
            rejections.append("ungrounded_title")
            continue

        accepted.append(candidate)

    merged = _merge(accepted)
    logger.info(
        "candidates.harvested",
        proposed=len(merged),
        from_outline=sum(1 for c in merged if c.declared_by_outline),
        rejected=len(rejections),
        rejection_reasons=sorted(set(rejections)),
    )
    return merged, rejections
