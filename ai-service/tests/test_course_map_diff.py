"""Reconciling a regenerated proposal against a confirmed map.

These are the student-trust tests. Everything here is about the AI declining to
undo a decision someone already made, and saying clearly what changed instead.
"""

from uuid import UUID, uuid4

from app.course_intelligence.diff import reconcile
from app.course_intelligence.identity import MatchBasis, match_topics
from app.course_intelligence.schemas import (
    ChangeType,
    ConfirmedMap,
    ConfirmedTopic,
    CourseMapProposal,
    CoverageAssessment,
    CoverageStatus,
    ProposedTopic,
    SourceReference,
)
from app.course_intelligence.vocabulary import merge_key

COURSE = uuid4()
MATERIAL = uuid4()
NEW_MATERIAL = uuid4()


def reference(material: UUID | None = None, locator: str = "page 1") -> SourceReference:
    return SourceReference(
        material_uuid=material or MATERIAL,
        source_unit_uuids=[uuid4()],
        locator=locator,
        excerpt="Normalization is a process applied to relational schemas.",
    )


def proposed(
    title: str,
    coverage: CoverageStatus = CoverageStatus.ADEQUATE,
    fingerprints: list[str] | None = None,
    origin_key: str | None = None,
) -> ProposedTopic:
    return ProposedTopic(
        title=title,
        origin_key=origin_key if origin_key is not None else merge_key(title),
        coverage=CoverageAssessment(
            status=coverage,
            confidence=0.8,
            supporting_refs=[reference()],
        ),
        source_refs=[reference()],
        evidence_fingerprints=fingerprints or [f"{MATERIAL}:page:1"],
    )


def confirmed_topic(
    title: str,
    origin_key: str | None = None,
    excluded: bool = False,
    student_edited: bool = True,
    coverage: CoverageStatus | None = None,
    fingerprints: list[str] | None = None,
) -> ConfirmedTopic:
    return ConfirmedTopic(
        uuid=uuid4(),
        title=title,
        origin_key=origin_key if origin_key is not None else merge_key(title),
        excluded=excluded,
        student_edited=student_edited,
        coverage_status=coverage,
        evidence_fingerprints=fingerprints or [],
    )


def proposal_of(*topics: ProposedTopic) -> CourseMapProposal:
    return CourseMapProposal(course_uuid=COURSE, topics=list(topics))


def map_of(*topics: ConfirmedTopic) -> ConfirmedMap:
    return ConfirmedMap(course_uuid=COURSE, topics=list(topics))


def titles(proposal: CourseMapProposal) -> list[str]:
    return [t.title for t in proposal.topics]


def change_types(proposal: CourseMapProposal) -> set[ChangeType]:
    return {c.change_type for c in proposal.changes}


# --- a rename survives regeneration ----------------------------------------------


def test_a_students_title_survives_new_material() -> None:
    """The mandatory rename case.

    The student shortened the AI's title. Regeneration finds the topic again
    under the original name and must not quietly change it back.
    """
    proposal = proposal_of(
        proposed("Database Normalization", origin_key="database normalization")
    )
    confirmed = map_of(
        confirmed_topic("Normalization", origin_key="database normalization")
    )

    reconcile(proposal, confirmed)

    assert titles(proposal) == ["Normalization"]


def test_no_duplicate_topic_appears_alongside_the_renamed_one() -> None:
    proposal = proposal_of(
        proposed("Database Normalization", origin_key="database normalization"),
        proposed("Indexing"),
    )
    confirmed = map_of(
        confirmed_topic("Normalization", origin_key="database normalization")
    )

    reconcile(proposal, confirmed)

    assert sorted(titles(proposal)) == ["Indexing", "Normalization"]


def test_a_rename_is_recognised_by_where_the_topic_was_found() -> None:
    """Identity holds up even when Laravel never returned the origin key."""
    fingerprint = [f"{MATERIAL}:page:7"]
    proposal = proposal_of(
        proposed("Database Normalization", fingerprints=fingerprint)
    )
    confirmed = map_of(
        confirmed_topic("Normalization", origin_key="", fingerprints=fingerprint)
    )

    matches = match_topics(proposal.topics, confirmed)

    assert len(matches) == 1
    assert next(iter(matches.values())).basis is MatchBasis.EVIDENCE_OVERLAP


def test_a_rename_is_suggested_when_the_student_never_set_the_title() -> None:
    """Their title still wins. The change is reported, not applied."""
    proposal = proposal_of(proposed("SQL Joins", origin_key="joins"))
    confirmed = map_of(
        confirmed_topic("Joins", origin_key="joins", student_edited=False)
    )

    reconcile(proposal, confirmed)

    assert titles(proposal) == ["Joins"]
    assert ChangeType.TOPIC_RENAME_SUGGESTED in change_types(proposal)


def test_no_rename_is_suggested_to_a_student_who_chose_the_title() -> None:
    proposal = proposal_of(
        proposed("Database Normalization", origin_key="database normalization")
    )
    confirmed = map_of(
        confirmed_topic(
            "Normalization",
            origin_key="database normalization",
            student_edited=True,
        )
    )

    reconcile(proposal, confirmed)

    assert ChangeType.TOPIC_RENAME_SUGGESTED not in change_types(proposal)


def test_a_confirmed_position_survives_regeneration() -> None:
    proposal = proposal_of(proposed("Joins"))
    existing = confirmed_topic("Joins")
    existing.sequence = 9

    reconcile(proposal, map_of(existing))

    assert proposal.topics[0].sequence == 9


# --- an exclusion survives everything --------------------------------------------


def test_an_excluded_topic_stays_out_when_new_material_names_it() -> None:
    """The mandatory exclusion case."""
    proposal = proposal_of(proposed("Advanced Calculus"), proposed("Addition"))
    confirmed = map_of(
        confirmed_topic("Advanced Calculus", excluded=True),
        confirmed_topic("Addition"),
    )

    reconcile(proposal, confirmed)

    assert titles(proposal) == ["Addition"]


def test_strong_new_evidence_asks_rather_than_reinstates() -> None:
    proposal = proposal_of(
        proposed("Advanced Calculus", coverage=CoverageStatus.STRONG)
    )
    confirmed = map_of(confirmed_topic("Advanced Calculus", excluded=True))

    reconcile(proposal, confirmed)

    assert titles(proposal) == []
    assert ChangeType.RECONSIDER_EXCLUSION in change_types(proposal)


def test_a_passing_mention_is_not_worth_asking_about() -> None:
    """Anything weaker than real teaching material would just be nagging."""
    proposal = proposal_of(
        proposed("Advanced Calculus", coverage=CoverageStatus.MENTION_ONLY)
    )
    confirmed = map_of(confirmed_topic("Advanced Calculus", excluded=True))

    reconcile(proposal, confirmed)

    assert proposal.changes == []


# --- reporting what moved ---------------------------------------------------------


def test_better_material_is_reported_without_adding_a_second_topic() -> None:
    proposal = proposal_of(
        proposed("Joins", coverage=CoverageStatus.STRONG)
    )
    confirmed = map_of(
        confirmed_topic("Joins", coverage=CoverageStatus.MENTION_ONLY)
    )

    reconcile(proposal, confirmed)

    assert len(proposal.topics) == 1
    assert ChangeType.COVERAGE_IMPROVED in change_types(proposal)


def test_a_deleted_source_is_reported_as_coverage_going_backwards() -> None:
    """The uncomfortable change, which is the one worth reporting most."""
    proposal = proposal_of(
        proposed("Joins", coverage=CoverageStatus.MENTION_ONLY)
    )
    confirmed = map_of(confirmed_topic("Joins", coverage=CoverageStatus.STRONG))

    reconcile(proposal, confirmed)

    assert ChangeType.COVERAGE_REDUCED in change_types(proposal)


def test_sources_starting_to_disagree_is_its_own_change() -> None:
    proposal = proposal_of(
        proposed("Addition", coverage=CoverageStatus.CONFLICTING)
    )
    confirmed = map_of(confirmed_topic("Addition", coverage=CoverageStatus.ADEQUATE))

    reconcile(proposal, confirmed)

    assert ChangeType.CONFLICT_DETECTED in change_types(proposal)


def test_new_evidence_under_an_existing_topic_is_reported() -> None:
    proposal = proposal_of(
        proposed(
            "Joins",
            fingerprints=[f"{MATERIAL}:page:1", f"{NEW_MATERIAL}:slide:4"],
        )
    )
    confirmed = map_of(
        confirmed_topic("Joins", fingerprints=[f"{MATERIAL}:page:1"])
    )

    reconcile(proposal, confirmed)

    assert ChangeType.SOURCE_ADDED in change_types(proposal)


def test_a_genuinely_new_topic_is_reported_as_added() -> None:
    proposal = proposal_of(proposed("Joins"), proposed("Window Functions"))
    confirmed = map_of(confirmed_topic("Joins"))

    reconcile(proposal, confirmed)

    added = [c for c in proposal.changes if c.change_type is ChangeType.TOPIC_ADDED]
    assert [c.topic_title for c in added] == ["Window Functions"]


def test_an_unsupported_topic_is_kept_and_only_queried() -> None:
    """A file that failed to index this run must not delete the student's work."""
    proposal = proposal_of(proposed("Joins"))
    confirmed = map_of(confirmed_topic("Joins"), confirmed_topic("Triggers"))

    reconcile(proposal, confirmed)

    suggested = [
        c
        for c in proposal.changes
        if c.change_type is ChangeType.TOPIC_REMOVAL_SUGGESTED
    ]
    assert [c.topic_title for c in suggested] == ["Triggers"]


def test_an_unchanged_course_reports_nothing() -> None:
    proposal = proposal_of(proposed("Joins", coverage=CoverageStatus.ADEQUATE))
    confirmed = map_of(
        confirmed_topic(
            "Joins",
            coverage=CoverageStatus.ADEQUATE,
            fingerprints=[f"{MATERIAL}:page:1"],
        )
    )

    reconcile(proposal, confirmed)

    assert proposal.changes == []


def test_a_first_proposal_has_nothing_to_defer_to() -> None:
    proposal = proposal_of(proposed("Joins"), proposed("Indexes"))

    reconcile(proposal, ConfirmedMap(course_uuid=COURSE))

    assert len(proposal.topics) == 2
    assert change_types(proposal) == {ChangeType.TOPIC_ADDED}
