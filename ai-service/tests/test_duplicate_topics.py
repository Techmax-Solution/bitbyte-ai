"""Duplicate topic candidates.

The rule under test is restraint: pairs are raised, never merged. Merging means
picking one of the student's titles and destroying the other, and nothing in the
text reliably separates a typing slip from a distinction the lecturer meant.
"""

from uuid import uuid4

from app.core.enums import MaterialType
from app.course_intelligence.candidates import (
    TopicCandidate,
    TopicEvidence,
    TopicOrigin,
)
from app.course_intelligence.duplicates import (
    DuplicatePair,
    best_partner,
    find_duplicates,
)
from app.course_intelligence.vocabulary import merge_key

MATERIAL = uuid4()


def candidate(title: str, parents: list[str] | None = None) -> TopicCandidate:
    return TopicCandidate(
        title=title,
        origin=TopicOrigin.MATERIAL_HEADING,
        parent_path=parents or [],
        evidence=[
            TopicEvidence(
                material_uuid=MATERIAL,
                source_unit_uuid=uuid4(),
                material_type=MaterialType.PDF,
                locator="page 1",
                heading_path=None,
                fingerprint=f"{MATERIAL}:page:1",
            )
        ],
    )


def pair_for(titles: list[str]) -> DuplicatePair | None:
    pairs = find_duplicates([candidate(title) for title in titles])
    return pairs[0] if pairs else None


# --- the case the specification names --------------------------------------------


def test_a_spelling_variant_is_raised_as_a_pair() -> None:
    found = pair_for(["Database Normalisation", "Database Normalization"])

    assert found is not None
    assert found.reason == "same_topic_spelled_differently"
    assert found.confidence >= 0.9


def test_both_titles_survive_the_comparison() -> None:
    """Nothing is collapsed. The student decides which spelling is theirs."""
    candidates = [candidate("Normalisation"), candidate("Normalization")]

    find_duplicates(candidates)

    assert [c.title for c in candidates] == ["Normalisation", "Normalization"]


def test_a_qualifier_does_not_make_a_different_topic() -> None:
    found = pair_for(["Introduction to SQL", "SQL"])

    assert found is not None
    assert found.confidence >= 0.9


def test_an_acronym_is_paired_with_its_expansion() -> None:
    found = pair_for(["ACID", "Atomicity Consistency Isolation Durability"])

    assert found is not None
    assert found.reason == "acronym_and_expansion"


def test_a_typing_slip_in_a_heading_is_caught() -> None:
    found = pair_for(["Normalization", "Nomralization"])

    assert found is not None
    assert found.reason == "probable_typing_slip"


# --- what must not be raised ------------------------------------------------------


def test_genuinely_different_topics_are_left_alone() -> None:
    assert pair_for(["Addition", "Multiplication"]) is None
    assert pair_for(["Inner Joins", "Database Indexes"]) is None


def test_a_subtopic_is_not_a_duplicate_of_its_parent() -> None:
    """The negative signal that keeps a real hierarchy intact.

    A slide headed "Joins" with the path "Joins > Inner Joins" yields both
    titles from the same page. Inviting the student to merge them would collapse
    a structure their lecturer built on purpose.
    """
    pairs = find_duplicates(
        [candidate("Joins"), candidate("Inner Joins", parents=["Joins"])]
    )

    assert pairs == []


def test_a_short_title_is_not_matched_on_edit_distance() -> None:
    """Two short titles a couple of letters apart are usually two topics."""
    assert pair_for(["Sets", "Bets"]) is None


# --- reporting --------------------------------------------------------------------


def test_each_pair_is_reported_once() -> None:
    pairs = find_duplicates(
        [candidate("Normalisation"), candidate("Normalization")]
    )

    assert len(pairs) == 1


def test_pairs_come_back_strongest_first() -> None:
    pairs = find_duplicates(
        [
            candidate("Normalisation"),
            candidate("Normalization"),
            candidate("Relational Algebra"),
            candidate("Relational Algebras Theory"),
        ]
    )

    assert [p.confidence for p in pairs] == sorted(
        (p.confidence for p in pairs), reverse=True
    )


def test_the_strongest_partner_for_one_topic_can_be_looked_up() -> None:
    pairs = find_duplicates(
        [candidate("Normalisation"), candidate("Normalization")]
    )

    found = best_partner(merge_key("Normalisation"), pairs)

    assert found is not None
    assert merge_key("Normalization") in found.keys


def test_a_topic_with_no_partner_looks_up_to_nothing() -> None:
    pairs = find_duplicates([candidate("Addition"), candidate("Multiplication")])

    assert best_partner(merge_key("Addition"), pairs) is None
