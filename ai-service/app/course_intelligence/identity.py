"""Topic identity across regenerations.

The failure this exists to prevent: a student renames "Database Normalization"
to "Normalization", new material arrives, the map is regenerated, and the AI
silently puts its own title back. The student then stops trusting anything they
edited, which costs more than the map was ever worth.

So a title cannot be the identity, because the title is exactly what the student
changes. Four ways of recognising a topic, tried strongest first:

**origin_key** - a stable key the service assigns and Laravel returns. Survives
any rename, and is the only route that always works.

**evidence fingerprints** - the places a topic was found, as
`material:locator_type:locator`. These survive reprocessing, which source unit
UUIDs do not: a UUID is minted per extraction run, so a reprocessed material
changes every one of them while the pages stay where they were.

**source unit UUIDs** - the weaker version of the same idea, kept because
Laravel already stores them and it works right up until a material is
reprocessed.

**normalised title** - last resort, using the aggressive key. Recognising the
student's topic is the goal here, so folding spelling and qualifiers is right,
which is the opposite of the conservative rule used when combining candidates
within a single proposal.

A confirmed topic claims at most one proposed topic. Without that, a weak title
match and a strong key match could both attach to the same confirmed entry and
the map would grow a duplicate of something the student already named.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import structlog

from app.course_intelligence.schemas import ConfirmedMap, ConfirmedTopic, ProposedTopic
from app.course_intelligence.vocabulary import match_key

logger = structlog.get_logger(__name__)

# Half the evidence in common. Below this the two are more likely neighbouring
# topics that happen to share a page than the same topic seen twice.
MIN_OVERLAP = 0.5


class MatchBasis(str, Enum):
    """How a proposed topic was recognised as one the student already has."""

    ORIGIN_KEY = "origin_key"
    EVIDENCE_OVERLAP = "evidence_overlap"
    SOURCE_UNIT_OVERLAP = "source_unit_overlap"
    TITLE = "title"


_STRENGTH = {
    MatchBasis.ORIGIN_KEY: 1.0,
    MatchBasis.EVIDENCE_OVERLAP: 0.8,
    MatchBasis.SOURCE_UNIT_OVERLAP: 0.65,
    MatchBasis.TITLE: 0.5,
}


@dataclass(frozen=True)
class TopicMatch:
    """A proposed topic recognised as one the student already confirmed."""

    proposed: ProposedTopic
    confirmed: ConfirmedTopic
    basis: MatchBasis
    confidence: float


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _evidence_match(
    proposed: ProposedTopic, confirmed: ConfirmedTopic
) -> tuple[MatchBasis, float] | None:
    """Recognise a topic by where it was found rather than what it is called."""
    fingerprints = _jaccard(
        set(proposed.evidence_fingerprints), set(confirmed.evidence_fingerprints)
    )
    if fingerprints >= MIN_OVERLAP:
        return MatchBasis.EVIDENCE_OVERLAP, fingerprints

    proposed_units = {
        str(uuid) for ref in proposed.source_refs for uuid in ref.source_unit_uuids
    }
    units = _jaccard(proposed_units, {str(u) for u in confirmed.source_unit_uuids})
    if units >= MIN_OVERLAP:
        return MatchBasis.SOURCE_UNIT_OVERLAP, units

    return None


def _score(
    proposed: ProposedTopic, confirmed: ConfirmedTopic
) -> tuple[MatchBasis, float] | None:
    """The strongest way these two can be shown to be the same topic."""
    if proposed.origin_key and proposed.origin_key == confirmed.origin_key:
        return MatchBasis.ORIGIN_KEY, 1.0

    found = _evidence_match(proposed, confirmed)
    if found is not None:
        return found

    if match_key(proposed.title) == match_key(confirmed.title):
        return MatchBasis.TITLE, 1.0

    return None


def match_topics(
    proposed: list[ProposedTopic], confirmed: ConfirmedMap
) -> dict[str, TopicMatch]:
    """Pair proposed topics with the confirmed topics they already are.

    Returned by proposed topic origin key. Every pairing is resolved globally
    rather than first-come: each confirmed topic keeps only its best claimant,
    so a weak title match cannot occupy a slot that a stable key match needs.
    """
    scored: list[tuple[float, float, ProposedTopic, ConfirmedTopic, MatchBasis]] = []

    for topic in proposed:
        for existing in confirmed.topics:
            found = _score(topic, existing)
            if found is None:
                continue
            basis, similarity = found
            scored.append((_STRENGTH[basis], similarity, topic, existing, basis))

    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)

    matches: dict[str, TopicMatch] = {}
    claimed_confirmed: set[str] = set()
    claimed_proposed: set[str] = set()

    for strength, similarity, topic, existing, basis in scored:
        confirmed_id = str(existing.uuid)
        proposed_id = str(topic.uuid)
        if confirmed_id in claimed_confirmed or proposed_id in claimed_proposed:
            continue

        claimed_confirmed.add(confirmed_id)
        claimed_proposed.add(proposed_id)
        matches[topic.origin_key] = TopicMatch(
            proposed=topic,
            confirmed=existing,
            basis=basis,
            confidence=round(strength * similarity, 3),
        )

    logger.info(
        "identity.matched",
        proposed=len(proposed),
        confirmed=len(confirmed.topics),
        matched=len(matches),
        by_basis=sorted({m.basis.value for m in matches.values()}),
        # A rename is only safe when something stabler than the title recognised
        # the topic, so how often that happens is worth watching.
        title_only=sum(
            1 for m in matches.values() if m.basis is MatchBasis.TITLE
        ),
    )
    return matches
