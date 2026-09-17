"""Prerequisite relationships between topics.

Three kinds, and the difference between them is what the student is told:

**explicit** - the material says so. "Joins requires Tables" is the lecturer
speaking, and it is quoted with the page it came from.

**structural** - the lecturer taught A before B in every material where both
appear, *and* B's own text names A. Sequence alone proves nothing, because a
document order can be arbitrary; sequence plus a back-reference is a real
signal that B was written expecting A.

**inferred** - a model's opinion. Produced only when a generation provider is
configured, and labelled so it never passes for something a source said.

Direction is the hard part and it is taken from the cue rather than guessed.
"A requires B" and "A is a prerequisite for B" point opposite ways, so each cue
carries its own direction, and a phrasing that does not place two known topics
on the right sides of the cue produces nothing at all. Silence is the correct
failure here: a reversed prerequisite sends a student to learn things in the
wrong order, which is worse than an edge that was never proposed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import structlog

from app.course_intelligence.candidates import TopicCandidate
from app.course_intelligence.schemas import EvidenceType, SourceReference
from app.course_intelligence.vocabulary import merge_key
from app.documents.source_units import SourceUnit

logger = structlog.get_logger(__name__)

# The lecturer stated the relationship in words.
EXPLICIT_CONFIDENCE = 0.85

# The lecturer stated it, but one side of the relationship came from the
# surrounding heading rather than from the sentence itself. Common in syllabi
# that write "Prerequisites: Algebra" beneath a topic heading.
HEADING_CONFIDENCE = 0.7

# Teaching order plus a back-reference.
STRUCTURAL_CONFIDENCE = 0.5

# A colon is deliberately not a boundary. "Prerequisites: Linear Algebra" is one
# statement, and splitting it leaves the cue with nothing on its right-hand side,
# which silently loses the commonest prerequisite phrasing in any syllabus.
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")

# Each cue splits a sentence in two. `tail_is_prerequisite` records which side
# has to be learned first, and the specific phrasings come before the general
# ones so "is a prerequisite for" is never read as a bare "prerequisite".
_CUES: tuple[tuple[re.Pattern[str], bool], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), tail_first)
    for pattern, tail_first in (
        (r"\bis\s+(?:a\s+)?(?:pre-?requisite|prerequisite)\s+(?:for|to)\b", False),
        (r"\bis\s+required\s+(?:for|before)\b", False),
        (r"\bis\s+needed\s+(?:for|before)\b", False),
        (r"\brequires?\s+(?:knowledge\s+of\s+|familiarity\s+with\s+)?", True),
        (r"\bbuilds?\s+(?:up)?on\b", True),
        (r"\bbuilt\s+(?:up)?on\b", True),
        (r"\bassumes?\s+(?:knowledge\s+of\s+|familiarity\s+with\s+)?", True),
        (r"\bdepends?\s+(?:up)?on\b", True),
        (r"\bpre-?requisites?\b\s*(?:is|are|include[sd]?)?\s*:?\s*", True),
        (r"\bbased\s+(?:up)?on\b", True),
        (r"\bfollows?\s+from\b", True),
        (r"\bcomes?\s+after\b", True),
        (r"\bcomes?\s+before\b", False),
        (r"\bafter\s+(?:studying|covering|learning)\b", True),
        (r"\bbefore\b", False),
    )
)


@dataclass
class DependencyEdge:
    """One proposed prerequisite relationship, keyed by topic merge key.

    Keys rather than UUIDs, because topics are not given identities until the
    proposal is assembled. That keeps this module a pure function of the
    material.
    """

    prerequisite_key: str
    dependent_key: str
    evidence_type: EvidenceType
    confidence: float
    explanation: str = ""
    source_refs: list[SourceReference] = field(default_factory=list)

    @property
    def pair(self) -> tuple[str, str]:
        return (self.prerequisite_key, self.dependent_key)


def _title_pattern(title: str) -> re.Pattern[str] | None:
    """A regex matching a topic title as it appears in running text.

    Built from the conservative key so casing, punctuation and hyphenation do
    not matter, with an optional plural on the final word. Deliberately no
    looser: a prerequisite edge drawn from a fuzzy match would reorder someone's
    revision on the strength of a coincidence.
    """
    tokens = merge_key(title).split()
    if not tokens:
        return None

    parts = [re.escape(token) for token in tokens]
    if not tokens[-1].endswith("s"):
        parts[-1] += "(?:s|es)?"
    return re.compile(r"\b" + r"\W+".join(parts) + r"\b", re.IGNORECASE)


def _mentioned(text: str, patterns: dict[str, re.Pattern[str]]) -> list[str]:
    """Which known topics a fragment of text names, in the order they appear."""
    found = [
        (match.start(), key)
        for key, pattern in patterns.items()
        if (match := pattern.search(text))
    ]
    return [key for _, key in sorted(found)]


def _reference(unit: SourceUnit, sentence: str) -> SourceReference:
    excerpt = " ".join(sentence.split())
    return SourceReference(
        material_uuid=unit.material_uuid,
        source_unit_uuids=[unit.uuid],
        locator=unit.citation(),
        heading_path=unit.heading_path or unit.heading,
        material_type=unit.material_type.value,
        reliability=unit.reliability().value,
        excerpt=excerpt[:237] + "..." if len(excerpt) > 240 else excerpt,
    )


def _explicit_edges(
    units: list[SourceUnit], patterns: dict[str, re.Pattern[str]]
) -> list[DependencyEdge]:
    """Edges the material states in words."""
    edges: list[DependencyEdge] = []

    for unit in units:
        heading_keys = _mentioned(unit.heading or "", patterns)

        for sentence in _SENTENCE.split(unit.normalized_text):
            if not sentence.strip():
                continue

            for cue, tail_is_prerequisite in _CUES:
                match = cue.search(sentence)
                if match is None:
                    continue

                head = _mentioned(sentence[: match.start()], patterns)
                tail = _mentioned(sentence[match.end() :], patterns)
                confidence = EXPLICIT_CONFIDENCE

                # "Prerequisites: Algebra" under a heading of "Calculus" names
                # only one side in the sentence. The heading supplies the other,
                # at lower confidence because the association is positional.
                if not head and heading_keys:
                    head = heading_keys
                    confidence = HEADING_CONFIDENCE

                if not head or not tail:
                    break

                first, second = (tail, head) if tail_is_prerequisite else (head, tail)
                for prerequisite in first:
                    for dependent in second:
                        if prerequisite == dependent:
                            continue
                        edges.append(
                            DependencyEdge(
                                prerequisite_key=prerequisite,
                                dependent_key=dependent,
                                evidence_type=EvidenceType.EXPLICIT,
                                confidence=confidence,
                                explanation="Your materials state this directly.",
                                source_refs=[_reference(unit, sentence)],
                            )
                        )
                break

    return edges


def _structural_edges(
    candidates: list[TopicCandidate],
    units: list[SourceUnit],
    patterns: dict[str, re.Pattern[str]],
) -> list[DependencyEdge]:
    """Edges from teaching order plus a back-reference.

    Order alone is not evidence: a document can be arranged any way at all. The
    edge is only proposed when the later topic's own text names the earlier one,
    which is the material itself saying it was written expecting that knowledge.
    """
    units_by_uuid = {unit.uuid: unit for unit in units}
    positions: dict[str, dict] = {}

    for candidate in candidates:
        for evidence in candidate.evidence:
            unit = units_by_uuid.get(evidence.source_unit_uuid)
            if unit is None:
                continue
            per_material = positions.setdefault(candidate.key, {})
            material = unit.material_uuid
            per_material[material] = min(
                per_material.get(material, unit.sequence), unit.sequence
            )

    texts: dict[str, list[SourceUnit]] = {}
    for candidate in candidates:
        texts[candidate.key] = [
            units_by_uuid[e.source_unit_uuid]
            for e in candidate.evidence
            if e.source_unit_uuid in units_by_uuid
        ]

    edges: list[DependencyEdge] = []

    for earlier in candidates:
        for later in candidates:
            if earlier.key == later.key:
                continue

            shared = set(positions.get(earlier.key, {})) & set(
                positions.get(later.key, {})
            )
            if not shared:
                continue
            # "Consistently precedes": in every material holding both, not
            # merely in the one that happens to be checked first.
            if any(
                positions[earlier.key][material] >= positions[later.key][material]
                for material in shared
            ):
                continue

            pattern = patterns.get(earlier.key)
            if pattern is None:
                continue

            citing = next(
                (
                    unit
                    for unit in texts[later.key]
                    if pattern.search(unit.normalized_text)
                ),
                None,
            )
            if citing is None:
                continue

            edges.append(
                DependencyEdge(
                    prerequisite_key=earlier.key,
                    dependent_key=later.key,
                    evidence_type=EvidenceType.STRUCTURAL,
                    confidence=STRUCTURAL_CONFIDENCE,
                    explanation=(
                        "Taught earlier in your materials, and referred back to "
                        "here."
                    ),
                    source_refs=[_reference(citing, citing.normalized_text[:240])],
                )
            )

    return edges


def _dedupe(edges: list[DependencyEdge]) -> list[DependencyEdge]:
    """One edge per pair, keeping the best-evidenced version and all citations."""
    best: dict[tuple[str, str], DependencyEdge] = {}

    for edge in edges:
        existing = best.get(edge.pair)
        if existing is None:
            best[edge.pair] = edge
            continue
        if edge.confidence > existing.confidence:
            edge.source_refs = edge.source_refs + existing.source_refs
            best[edge.pair] = edge
        else:
            existing.source_refs.extend(edge.source_refs)

    return list(best.values())


def find_cycles(edges: list[DependencyEdge]) -> list[list[str]]:
    """Every prerequisite loop in the graph, as the path that closes it.

    Depth-first with three colours: white unvisited, grey on the current path,
    black finished. Meeting grey means the path has come back on itself, and the
    slice of the stack from that node is the cycle to report.
    """
    graph: dict[str, list[str]] = {}
    for edge in edges:
        graph.setdefault(edge.prerequisite_key, []).append(edge.dependent_key)
        graph.setdefault(edge.dependent_key, [])

    WHITE, GREY, BLACK = 0, 1, 2
    colour = dict.fromkeys(graph, WHITE)
    stack: list[str] = []
    cycles: list[list[str]] = []
    seen: set[frozenset[str]] = set()

    def walk(node: str) -> None:
        colour[node] = GREY
        stack.append(node)

        for neighbour in graph[node]:
            if colour[neighbour] == GREY:
                cycle = stack[stack.index(neighbour) :] + [neighbour]
                if frozenset(cycle) not in seen:
                    seen.add(frozenset(cycle))
                    cycles.append(cycle)
            elif colour[neighbour] == WHITE:
                walk(neighbour)

        stack.pop()
        colour[node] = BLACK

    for node in graph:
        if colour[node] == WHITE:
            walk(node)

    return cycles


def validate_graph(
    edges: list[DependencyEdge],
) -> tuple[list[DependencyEdge], list[str]]:
    """Reduce proposed edges to a usable graph, saying what was removed and why.

    Self-edges go silently because they are meaningless rather than
    interesting. Cycles do not: a prerequisite loop means a study plan with no
    starting point, so the weakest edge in each loop is dropped to break it and
    the loop is reported. Removing the weakest is the least destructive repair,
    and reporting it is what stops the repair from being a quiet rewrite of what
    the material said.
    """
    kept = _dedupe(
        [edge for edge in edges if edge.prerequisite_key != edge.dependent_key]
    )
    issues: list[str] = []

    while True:
        cycles = find_cycles(kept)
        if not cycles:
            break

        cycle = cycles[0]
        in_cycle = set(zip(cycle, cycle[1:], strict=False))
        candidates = [edge for edge in kept if edge.pair in in_cycle]
        if not candidates:
            break

        weakest = min(candidates, key=lambda e: e.confidence)
        kept.remove(weakest)
        issues.append(
            "dependency_cycle: "
            + " -> ".join(cycle)
            + f" (dropped {weakest.prerequisite_key} -> {weakest.dependent_key})"
        )

    return sorted(kept, key=lambda e: (-e.confidence, e.pair)), issues


def propose_dependencies(
    candidates: list[TopicCandidate], units: list[SourceUnit]
) -> tuple[list[DependencyEdge], list[str]]:
    """Propose prerequisites for a course, with the problems found along the way."""
    patterns = {
        candidate.key: pattern
        for candidate in candidates
        if (pattern := _title_pattern(candidate.title)) is not None
    }

    explicit = _explicit_edges(units, patterns)
    structural = _structural_edges(candidates, units, patterns)
    edges, issues = validate_graph(explicit + structural)

    logger.info(
        "dependencies.proposed",
        topics=len(candidates),
        explicit=sum(1 for e in edges if e.evidence_type is EvidenceType.EXPLICIT),
        structural=sum(1 for e in edges if e.evidence_type is EvidenceType.STRUCTURAL),
        issues=len(issues),
    )
    return edges, issues
