"""Scope classification.

Scope is about authority, not volume: who said this topic is on the course. The
tests below protect the ordering of that authority, and above all that the
student sits at the top of it.
"""

from uuid import UUID, uuid4

from app.core.enums import MaterialType
from app.course_intelligence.candidates import (
    TopicCandidate,
    TopicEvidence,
    TopicOrigin,
)
from app.course_intelligence.outline import ScopeItem
from app.course_intelligence.schemas import (
    ConfirmedMap,
    ConfirmedTopic,
    ReviewFlag,
    ScopeStatus,
)
from app.course_intelligence.scope import (
    build_context,
    classify_all,
    classify_scope,
)
from app.course_intelligence.vocabulary import merge_key

SYLLABUS = uuid4()
LECTURE = uuid4()
MY_NOTES = uuid4()
PAST_PAPER = uuid4()


def evidence(
    material_uuid: UUID | None = None,
    material_type: MaterialType = MaterialType.PDF,
    reliability: str = "high",
) -> TopicEvidence:
    material = material_uuid or LECTURE
    return TopicEvidence(
        material_uuid=material,
        source_unit_uuid=uuid4(),
        material_type=material_type,
        locator="page 1",
        heading_path=None,
        fingerprint=f"{material}:page:1",
        reliability=reliability,
    )


def candidate(
    title: str,
    origin: TopicOrigin = TopicOrigin.MATERIAL_HEADING,
    sources: list[TopicEvidence] | None = None,
) -> TopicCandidate:
    return TopicCandidate(
        title=title,
        origin=origin,
        evidence=sources if sources is not None else [evidence()],
    )


def declared(title: str) -> ScopeItem:
    return ScopeItem(
        title=title,
        depth=1,
        material_uuid=SYLLABUS,
        locator="page 1",
        evidence_fingerprint=f"{SYLLABUS}:page:1",
    )


# --- the ladder of authority ----------------------------------------------------


def test_a_syllabus_entry_confirms_scope() -> None:
    topic = candidate(
        "Multiplication",
        origin=TopicOrigin.OUTLINE_LIST_ITEM,
        sources=[evidence(SYLLABUS, MaterialType.COURSE_OUTLINE)],
    )
    context = build_context([declared("Multiplication")], [topic])

    decision = classify_scope(topic, context)

    assert decision.status is ScopeStatus.CONFIRMED_SCOPE
    assert decision.confidence > 0.9


def test_a_lecture_heading_is_not_a_topic_when_a_syllabus_exists() -> None:
    """Teaching something undeclared does not invent curriculum when outline exists.

    Lecturers cover background and asides that the course never assesses. With a
    reliable syllabus, those headings stay out of the course map.
    """
    topic = candidate("Bitwise Tricks")
    context = build_context([declared("Multiplication")], [topic])

    decision = classify_scope(topic, context)

    assert decision.status is ScopeStatus.NOT_IN_SCOPE
    assert decision.reason == "undeclared_when_outline_authoritative"


def test_a_lecture_heading_is_probable_without_a_syllabus() -> None:
    topic = candidate("Bitwise Tricks")
    context = build_context([], [topic])

    decision = classify_scope(topic, context)

    assert decision.status is ScopeStatus.PROBABLE_SCOPE
    assert decision.reason == "taught_in_course_material"


def test_material_the_student_uploaded_themselves_is_only_inferred() -> None:
    lecture = candidate("Multiplication")
    mine = candidate("Modular Arithmetic", sources=[evidence(MY_NOTES)])
    context = build_context([], [lecture, mine], student_material_uuids={MY_NOTES})

    assert classify_scope(lecture, context).status is ScopeStatus.PROBABLE_SCOPE
    assert classify_scope(mine, context).status is ScopeStatus.INFERRED_SCOPE


def test_a_topic_the_system_grouped_itself_can_never_be_confirmed() -> None:
    """Only a document can declare scope."""
    topic = candidate("Number Theory", origin=TopicOrigin.GENERATED)
    context = build_context([declared("Number Theory")], [topic])

    decision = classify_scope(topic, context)

    assert decision.status is ScopeStatus.INFERRED_SCOPE
    assert ReviewFlag.AI_INFERRED in decision.flags


# --- the student outranks the evidence ------------------------------------------


def test_an_exclusion_survives_new_material_under_the_original_title() -> None:
    """The mandatory exclusion case, at the scope layer.

    A student who removed a topic must not have it reinstated because a fresh
    upload happens to name it again.
    """
    topic = candidate(
        "Multiplication",
        origin=TopicOrigin.OUTLINE_LIST_ITEM,
        sources=[evidence(SYLLABUS, MaterialType.COURSE_OUTLINE), evidence()],
    )
    confirmed = ConfirmedMap(
        course_uuid=uuid4(),
        topics=[
            ConfirmedTopic(
                uuid=uuid4(),
                title="Multiplication",
                origin_key=merge_key("Multiplication"),
                excluded=True,
            )
        ],
    )
    context = build_context([declared("Multiplication")], [topic], confirmed)

    decision = classify_scope(topic, context)

    assert decision.status is ScopeStatus.NOT_IN_SCOPE
    assert decision.reason == "excluded_by_student"


def test_an_exclusion_holds_even_when_the_origin_key_is_missing() -> None:
    """Laravel may not round-trip origin_key, so the title is a fallback."""
    topic = candidate("Long Division")
    confirmed = ConfirmedMap(
        course_uuid=uuid4(),
        topics=[
            ConfirmedTopic(uuid=uuid4(), title="long division!", excluded=True)
        ],
    )
    context = build_context([], [topic], confirmed)

    assert classify_scope(topic, context).status is ScopeStatus.NOT_IN_SCOPE


def test_a_topic_the_student_kept_is_untouched_by_exclusion_matching() -> None:
    topic = candidate("Long Division")
    confirmed = ConfirmedMap(
        course_uuid=uuid4(),
        topics=[
            ConfirmedTopic(uuid=uuid4(), title="Long Division", excluded=False)
        ],
    )
    context = build_context([], [topic], confirmed)

    assert classify_scope(topic, context).status is ScopeStatus.PROBABLE_SCOPE


# --- spelling variants are paired, never merged ---------------------------------


def test_a_spelling_variant_is_flagged_rather_than_promoted() -> None:
    """The duplicate case, seen from the scope side.

    Upgrading to confirmed_scope would mean acting on a fuzzy match, which is
    one step from silently collapsing two titles into whichever spelling the
    system preferred.
    """
    topic = candidate("Database Normalization")
    context = build_context([declared("Database Normalisation")], [topic])

    decision = classify_scope(topic, context)

    assert decision.status is ScopeStatus.PROBABLE_SCOPE
    assert ReviewFlag.POSSIBLE_DUPLICATE in decision.flags
    assert decision.near_outline_title == "Database Normalisation"


# --- honest ignorance -----------------------------------------------------------


def test_a_course_of_personal_notes_alone_yields_unknown_not_inferred() -> None:
    """With no authority anywhere in the course, there is nothing to infer from."""
    topic = candidate("Modular Arithmetic", sources=[evidence(MY_NOTES)])
    context = build_context([], [topic], student_material_uuids={MY_NOTES})

    decision = classify_scope(topic, context)

    assert not context.has_scope_anchor
    assert decision.status is ScopeStatus.UNKNOWN
    assert decision.confidence == 0.0


def test_a_candidate_with_no_evidence_is_unknown() -> None:
    context = build_context([], [])

    decision = classify_scope(candidate("Multiplication", sources=[]), context)

    assert decision.status is ScopeStatus.UNKNOWN
    assert decision.reason == "no_usable_evidence"


def test_an_outline_that_parsed_to_nothing_is_not_treated_as_a_syllabus() -> None:
    """A two-column PDF that extracted badly declares nothing.

    Counting it as a complete syllabus would mark every genuine topic as
    undeclared, which reads as a finding rather than as a failed parse.
    """
    topic = candidate("Multiplication")
    context = build_context([], [topic])

    assert not context.has_outline
    assert classify_scope(topic, context).reason == "taught_in_course_material"


def test_scope_read_off_unreliable_pages_loses_confidence() -> None:
    topic = candidate(
        "Multiplication",
        origin=TopicOrigin.OUTLINE_LIST_ITEM,
        sources=[
            evidence(SYLLABUS, MaterialType.COURSE_OUTLINE, reliability="low")
        ],
    )
    context = build_context([declared("Multiplication")], [topic])

    decision = classify_scope(topic, context)

    # The syllabus is still the syllabus; only the certainty moves.
    assert decision.status is ScopeStatus.CONFIRMED_SCOPE
    assert decision.confidence <= 0.5
    assert ReviewFlag.LOW_CONFIDENCE in decision.flags


def test_one_good_source_is_enough_to_keep_full_confidence() -> None:
    topic = candidate(
        "Multiplication",
        sources=[evidence(reliability="low"), evidence(reliability="high")],
    )
    context = build_context([], [topic])

    assert ReviewFlag.LOW_CONFIDENCE not in classify_scope(topic, context).flags


# --- past papers ----------------------------------------------------------------


def test_a_topic_only_ever_examined_is_probable_and_flagged() -> None:
    """Descriptive, not predictive: it says this was examined, not that it will be."""
    topic = candidate(
        "Matrix Inversion",
        sources=[evidence(PAST_PAPER, MaterialType.PAST_QUESTIONS)],
    )
    context = build_context([declared("Multiplication")], [topic])

    decision = classify_scope(topic, context)

    assert decision.status is ScopeStatus.PROBABLE_SCOPE
    assert decision.reason == "examined_in_a_past_paper"
    assert ReviewFlag.OUT_OF_SYLLABUS in decision.flags


def test_a_past_paper_is_not_flagged_when_there_is_no_syllabus_to_contradict() -> None:
    topic = candidate(
        "Matrix Inversion",
        sources=[evidence(PAST_PAPER, MaterialType.PAST_QUESTIONS)],
    )
    context = build_context([], [topic])

    assert ReviewFlag.OUT_OF_SYLLABUS not in classify_scope(topic, context).flags


def test_a_past_paper_alone_does_not_make_a_course_scope_anchored() -> None:
    """An old exam is not the course speaking about itself."""
    topic = candidate(
        "Matrix Inversion",
        sources=[evidence(PAST_PAPER, MaterialType.PAST_QUESTIONS)],
    )

    assert not build_context([], [topic]).has_scope_anchor


# --- the whole course -----------------------------------------------------------


def test_classifying_a_course_keys_decisions_the_way_candidates_are_keyed() -> None:
    topics = [
        candidate(
            "Addition",
            origin=TopicOrigin.OUTLINE_LIST_ITEM,
            sources=[evidence(SYLLABUS, MaterialType.COURSE_OUTLINE)],
        ),
        candidate("Carrying"),
    ]
    context = build_context([declared("Addition")], topics)

    decisions = classify_all(topics, context)

    assert set(decisions) == {t.key for t in topics}
    assert decisions[merge_key("Addition")].status is ScopeStatus.CONFIRMED_SCOPE
    assert decisions[merge_key("Carrying")].status is ScopeStatus.NOT_IN_SCOPE
    assert (
        decisions[merge_key("Carrying")].reason
        == "undeclared_when_outline_authoritative"
    )
