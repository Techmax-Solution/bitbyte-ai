"""Duplicate topic candidates.

Two topics that are probably the same thing get raised as a pair for the
student to judge. They are never merged.

That restraint is the whole design. Merging means choosing one title and
destroying the other, and the system is not in a position to choose: a lecturer
who writes "Normalisation" in the syllabus and "Normalization" on a slide made
a typing slip, but a lecturer who writes "Joins" and "Inner Joins" drew a real
distinction between a topic and its subtopic. Nothing in the text separates
those two cases reliably, so the student separates them.

`match_key` does the heavy lifting here. It is the aggressive key, folding
spelling, plurals and qualifiers, and it exists precisely so that this module
can be confident while `merge_key` stays conservative enough to combine
silently elsewhere.

One negative signal matters as much as the positive ones: a pair already
standing in a parent-child relationship is a hierarchy, not a duplication.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from app.course_intelligence.candidates import TopicCandidate
from app.course_intelligence.vocabulary import (
    acronym_of,
    canonical_tokens,
    edit_distance,
    is_contained,
    merge_key,
    token_overlap,
)

logger = structlog.get_logger(__name__)

# Same topic after folding spelling, plurals and qualifiers, but written
# differently. This is the case the phase specification names, and it is about
# as certain as a duplicate gets without asking.
SAME_MATCH_KEY_CONFIDENCE = 0.9

# An acronym and its expansion. Recognised structurally rather than from a list
# of known acronyms, so it works for whatever a lecturer coined this term.
ACRONYM_CONFIDENCE = 0.8

# Nearly the same words in nearly the same proportion.
OVERLAP_CONFIDENCE = 0.75
OVERLAP_THRESHOLD = 0.8

# A typing slip in a heading. Transpositions count as one edit, because
# "Nomralization" is one mistake rather than two.
TYPO_CONFIDENCE = 0.7
MAX_TYPO_EDITS = 2
MIN_TYPO_LENGTH = 9

# One title's words wholly inside another's. The weakest signal by far, since
# most such pairs are a topic and its subtopic rather than a duplication.
CONTAINMENT_CONFIDENCE = 0.55

MIN_CONFIDENCE = 0.5


@dataclass(frozen=True)
class DuplicatePair:
    """Two candidates that may be the same topic, and why we think so."""

    left_key: str
    right_key: str
    left_title: str
    right_title: str
    confidence: float
    reason: str

    @property
    def keys(self) -> frozenset[str]:
        return frozenset({self.left_key, self.right_key})


def _is_hierarchical(left: TopicCandidate, right: TopicCandidate) -> bool:
    """Whether one candidate is the other's parent.

    A slide headed "Joins" with the path "Joins > Inner Joins" yields both
    titles from the same page, and they are a topic and its subtopic. Calling
    that a duplicate would invite the student to collapse a structure their
    lecturer built on purpose.
    """
    left_key, right_key = left.key, right.key
    return any(
        merge_key(ancestor) in {left_key, right_key}
        for candidate in (left, right)
        for ancestor in candidate.parent_path
    )


def _compare(left: TopicCandidate, right: TopicCandidate) -> DuplicatePair | None:
    """Judge one pair, returning the strongest signal that fires."""
    left_title, right_title = left.title, right.title

    if _is_hierarchical(left, right):
        return None

    def pair(confidence: float, reason: str) -> DuplicatePair:
        return DuplicatePair(
            left_key=left.key,
            right_key=right.key,
            left_title=left_title,
            right_title=right_title,
            confidence=confidence,
            reason=reason,
        )

    left_tokens = canonical_tokens(left_title)
    right_tokens = canonical_tokens(right_title)

    if left_tokens == right_tokens:
        return pair(SAME_MATCH_KEY_CONFIDENCE, "same_topic_spelled_differently")

    left_acronym = acronym_of(left_title)
    right_acronym = acronym_of(right_title)
    flat_left = "".join(left_tokens)
    flat_right = "".join(right_tokens)
    if (left_acronym and left_acronym == flat_right) or (
        right_acronym and right_acronym == flat_left
    ):
        return pair(ACRONYM_CONFIDENCE, "acronym_and_expansion")

    overlap = token_overlap(left_title, right_title)
    if overlap >= OVERLAP_THRESHOLD:
        return pair(OVERLAP_CONFIDENCE, "nearly_the_same_words")

    left_key, right_key = left.key, right.key
    if (
        min(len(left_key), len(right_key)) >= MIN_TYPO_LENGTH
        and abs(len(left_key) - len(right_key)) <= MAX_TYPO_EDITS
        and edit_distance(left_key, right_key) <= MAX_TYPO_EDITS
    ):
        return pair(TYPO_CONFIDENCE, "probable_typing_slip")

    if is_contained(left_title, right_title) or is_contained(right_title, left_title):
        return pair(CONTAINMENT_CONFIDENCE, "one_title_contains_the_other")

    return None


def find_duplicates(candidates: list[TopicCandidate]) -> list[DuplicatePair]:
    """Raise every pair of candidates that may name the same topic.

    Quadratic in the number of topics, which is the right trade at course scale:
    a large syllabus holds a few hundred topics, and the comparisons are string
    operations over titles rather than anything touching the documents.
    """
    pairs: list[DuplicatePair] = []
    seen: set[frozenset[str]] = set()

    for index, left in enumerate(candidates):
        for right in candidates[index + 1 :]:
            if left.key == right.key:
                # Already one candidate as far as the conservative key is
                # concerned; `_merge` in the harvester handled it.
                continue

            found = _compare(left, right)
            if found is None or found.confidence < MIN_CONFIDENCE:
                continue
            if found.keys in seen:
                continue

            seen.add(found.keys)
            pairs.append(found)

    ranked = sorted(pairs, key=lambda p: (-p.confidence, p.left_key))
    logger.info(
        "duplicates.detected",
        topics=len(candidates),
        pairs=len(ranked),
        reasons=sorted({p.reason for p in ranked}),
    )
    return ranked


def best_partner(key: str, pairs: list[DuplicatePair]) -> DuplicatePair | None:
    """The strongest duplicate candidate involving one topic, if any."""
    involving = [p for p in pairs if key in p.keys]
    return max(involving, key=lambda p: p.confidence) if involving else None
