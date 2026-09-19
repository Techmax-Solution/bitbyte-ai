"""Structured visuals."""

from __future__ import annotations

import re

import structlog

from app.tutor.concepts import ConceptPart, defining_sentence, sentences
from app.tutor.evidence import TopicEvidence
from app.tutor.schemas import (
    ContentProvenance,
    LessonCitation,
    VisualSpec,
    VisualType,
)

logger = structlog.get_logger(__name__)

# Ordered-process markers. A source describing "first ... then ... finally" is
# describing a sequence, and a flow shows that better than prose does.
_SEQUENCE_MARKERS = re.compile(
    r"\b(first|second|third|next|then|after that|finally|step \d+|\d+\.)\b",
    re.IGNORECASE,
)


def _comparison(
    topic_title: str,
    own_sentence: str,
    siblings: list[tuple[str, str, LessonCitation | None]],
    citations: list[LessonCitation],
) -> VisualSpec:
    """Two or more concepts side by side."""
    rows = [{"concept": topic_title, "description": own_sentence}]
    rows.extend(
        {"concept": name, "description": sentence} for name, sentence, _ in siblings
    )

    lines = [f"{row['concept']}: {row['description']}" for row in rows]
    return VisualSpec(
        visual_type=VisualType.COMPARISON,
        title=f"{topic_title} compared with "
        + ", ".join(name for name, _, _ in siblings),
        specification={
            "columns": ["concept", "description"],
            "rows": rows,
        },
        text_alternative="A comparison of " + "; ".join(lines),
        caption="Each row states what one of these does, in your materials' own words.",
        source_refs=citations,
        provenance=ContentProvenance.COURSE_SOURCE,
    )


def _flow(
    topic_title: str, steps: list[str], citations: list[LessonCitation]
) -> VisualSpec:
    """An ordered process, as numbered stages."""
    nodes = [{"id": f"s{n}", "label": step} for n, step in enumerate(steps, start=1)]
    edges = [
        {"from": f"s{n}", "to": f"s{n + 1}"} for n in range(1, len(steps))
    ]
    numbered = "; ".join(f"{n}. {step}" for n, step in enumerate(steps, start=1))
    return VisualSpec(
        visual_type=VisualType.FLOW,
        title=f"How {topic_title} proceeds",
        specification={"nodes": nodes, "edges": edges, "direction": "vertical"},
        text_alternative=f"{topic_title} in order: {numbered}",
        caption="The stages run in this order.",
        source_refs=citations,
        provenance=ContentProvenance.COURSE_SOURCE,
    )


def _relationship(
    topic_title: str, parts: list[ConceptPart], citations: list[LessonCitation]
) -> VisualSpec:
    """A concept and the parts its definition is made of."""
    nodes = [{"id": "root", "label": topic_title}]
    edges = []
    for index, part in enumerate(parts, start=1):
        nodes.append({"id": f"p{index}", "label": part.label})
        edges.append({"from": "root", "to": f"p{index}", "label": "involves"})

    joined = ", ".join(part.label for part in parts)
    return VisualSpec(
        visual_type=VisualType.RELATIONSHIP,
        title=f"What {topic_title} involves",
        specification={"nodes": nodes, "edges": edges},
        text_alternative=f"{topic_title} involves: {joined}.",
        caption="Each branch is one part of the definition in your materials.",
        source_refs=citations,
        provenance=ContentProvenance.COURSE_SOURCE,
    )


def build_visual(
    topic_title: str,
    evidence: TopicEvidence,
    parts: list[ConceptPart],
    sibling_names: list[str] | None = None,
) -> VisualSpec | None:
    """The most useful visual this material can support, or none."""
    if not evidence.supporting:
        return None

    citations = evidence.citations()
    own_sentence = ""
    for result in evidence.supporting:
        own_sentence = defining_sentence(result.text, topic_title)
        if own_sentence:
            break

    # A contrast beats everything else when the material supports one.
    siblings: list[tuple[str, str, LessonCitation | None]] = []
    for name in sibling_names or []:
        for result in evidence.supporting:
            sentence = defining_sentence(result.text, name, strict=True)
            if sentence and sentence != own_sentence:
                siblings.append(
                    (name, sentence, LessonCitation.from_search_result(result))
                )
                break
    if siblings and own_sentence:
        return _comparison(topic_title, own_sentence, siblings[:2], citations)

    # An ordered process, if the source describes one.
    for result in evidence.supporting:
        found = [s for s in sentences(result.text) if _SEQUENCE_MARKERS.search(s)]
        if len(found) >= 2:
            return _flow(topic_title, found[:5], citations)

    if len(parts) >= 2:
        return _relationship(topic_title, parts, citations)

    logger.info(
        "tutor.visual_skipped",
        reason="no_structure_in_sources",
        topic=topic_title,
    )
    return None
