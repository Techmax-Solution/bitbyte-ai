"""Prerequisite proposals.

Direction is what these tests mostly protect. An edge pointing the wrong way
sends a student to learn things in the wrong order, which is worse than an edge
that was never proposed, so a phrasing the cues cannot place confidently must
produce nothing rather than a guess.
"""

from uuid import uuid4

from app.core.enums import MaterialType
from app.course_intelligence.candidates import (
    TopicCandidate,
    TopicEvidence,
    TopicOrigin,
)
from app.course_intelligence.dependencies import (
    DependencyEdge,
    find_cycles,
    propose_dependencies,
    validate_graph,
)
from app.course_intelligence.schemas import EvidenceType
from app.course_intelligence.vocabulary import merge_key
from app.documents.source_units import (
    ContentType,
    ExtractionMethod,
    LocatorType,
    SourceUnit,
    content_hash,
    measure,
)

COURSE = uuid4()
MATERIAL = uuid4()
OTHER_MATERIAL = uuid4()


def make_unit(
    text: str,
    sequence: int = 0,
    heading: str | None = None,
    material=None,
    locator: int = 1,
) -> SourceUnit:
    return SourceUnit(
        material_uuid=material or MATERIAL,
        course_uuid=COURSE,
        material_type=MaterialType.PDF,
        locator_type=LocatorType.PAGE,
        locator_value=locator,
        heading=heading,
        heading_path=heading,
        raw_text=text,
        normalized_text=text,
        content_type=ContentType.PARAGRAPH,
        sequence=sequence,
        extraction_method=ExtractionMethod.NATIVE,
        extraction_confidence=0.98,
        statistics=measure(text),
        content_hash=content_hash(text),
    )


def topic(title: str, units: list[SourceUnit]) -> TopicCandidate:
    return TopicCandidate(
        title=title,
        origin=TopicOrigin.MATERIAL_HEADING,
        evidence=[
            TopicEvidence(
                material_uuid=unit.material_uuid,
                source_unit_uuid=unit.uuid,
                material_type=unit.material_type,
                locator=unit.citation(),
                heading_path=unit.heading_path,
                fingerprint=f"{unit.material_uuid}:page:{unit.locator_value}",
            )
            for unit in units
        ],
    )


def edge(prerequisite: str, dependent: str, confidence: float = 0.8) -> DependencyEdge:
    return DependencyEdge(
        prerequisite_key=merge_key(prerequisite),
        dependent_key=merge_key(dependent),
        evidence_type=EvidenceType.EXPLICIT,
        confidence=confidence,
    )


def pairs(edges: list[DependencyEdge]) -> set[tuple[str, str]]:
    return {e.pair for e in edges}


# --- what the material says -------------------------------------------------------


def test_a_stated_requirement_becomes_an_explicit_edge() -> None:
    unit = make_unit("Joins requires Tables to be understood first.")
    candidates = [topic("Joins", [unit]), topic("Tables", [unit])]

    edges, _ = propose_dependencies(candidates, [unit])

    assert pairs(edges) == {(merge_key("Tables"), merge_key("Joins"))}
    assert edges[0].evidence_type is EvidenceType.EXPLICIT


def test_the_opposite_phrasing_points_the_opposite_way() -> None:
    """"A requires B" and "A is a prerequisite for B" are mirror images."""
    unit = make_unit("Tables is a prerequisite for Joins.")
    candidates = [topic("Joins", [unit]), topic("Tables", [unit])]

    edges, _ = propose_dependencies(candidates, [unit])

    assert pairs(edges) == {(merge_key("Tables"), merge_key("Joins"))}


def test_a_prerequisite_line_takes_its_other_half_from_the_heading() -> None:
    """The commonest syllabus shape: a heading, then "Prerequisites: ..."."""
    unit = make_unit("Prerequisites: Linear Algebra", heading="Machine Learning")
    candidates = [
        topic("Machine Learning", [unit]),
        topic("Linear Algebra", [unit]),
    ]

    edges, _ = propose_dependencies(candidates, [unit])

    assert pairs(edges) == {
        (merge_key("Linear Algebra"), merge_key("Machine Learning"))
    }
    # Lower than a sentence that names both sides: the association is positional.
    assert edges[0].confidence < 0.85


def test_an_explicit_edge_quotes_the_page_it_came_from() -> None:
    unit = make_unit("Joins builds on Tables.")
    candidates = [topic("Joins", [unit]), topic("Tables", [unit])]

    edges, _ = propose_dependencies(candidates, [unit])

    assert edges[0].source_refs
    assert edges[0].source_refs[0].locator == "page 1"
    assert "Tables" in edges[0].source_refs[0].excerpt


def test_a_cue_naming_only_one_known_topic_proposes_nothing() -> None:
    """Silence beats a guessed direction."""
    unit = make_unit("Joins requires a good night of sleep.")
    candidates = [topic("Joins", [unit])]

    edges, _ = propose_dependencies(candidates, [unit])

    assert edges == []


def test_prose_without_a_cue_proposes_nothing() -> None:
    unit = make_unit("Joins and Tables are both covered this term.")
    candidates = [topic("Joins", [unit]), topic("Tables", [unit])]

    edges, _ = propose_dependencies(candidates, [unit])

    assert edges == []


# --- teaching order ---------------------------------------------------------------


def test_order_plus_a_back_reference_is_a_structural_edge() -> None:
    first = make_unit("Adding two numbers.", sequence=0, heading="Addition")
    second = make_unit(
        "Repeated addition is how this works.", sequence=1, heading="Multiplication"
    )
    candidates = [topic("Addition", [first]), topic("Multiplication", [second])]

    edges, _ = propose_dependencies(candidates, [first, second])

    assert pairs(edges) == {(merge_key("Addition"), merge_key("Multiplication"))}
    assert edges[0].evidence_type is EvidenceType.STRUCTURAL


def test_order_on_its_own_is_not_evidence() -> None:
    """A document can be arranged any way at all.

    Without the later topic naming the earlier one, sequence says only that
    someone had to put one page before the other.
    """
    first = make_unit("Adding two numbers.", sequence=0, heading="Addition")
    second = make_unit("Taking numbers away.", sequence=1, heading="Subtraction")
    candidates = [topic("Addition", [first]), topic("Subtraction", [second])]

    edges, _ = propose_dependencies(candidates, [first, second])

    assert edges == []


def test_an_inconsistent_order_across_materials_proposes_nothing() -> None:
    """One deck teaching them the other way round withdraws the claim."""
    lecture_first = make_unit("Adding.", sequence=0, heading="Addition")
    lecture_second = make_unit(
        "Repeated addition.", sequence=1, heading="Multiplication"
    )
    revision_first = make_unit(
        "Repeated addition.", sequence=0, heading="Multiplication",
        material=OTHER_MATERIAL,
    )
    revision_second = make_unit(
        "Adding.", sequence=1, heading="Addition", material=OTHER_MATERIAL
    )
    units = [lecture_first, lecture_second, revision_first, revision_second]
    candidates = [
        topic("Addition", [lecture_first, revision_second]),
        topic("Multiplication", [lecture_second, revision_first]),
    ]

    edges, _ = propose_dependencies(candidates, units)

    assert edges == []


def test_a_stated_requirement_outranks_teaching_order() -> None:
    first = make_unit("Adding.", sequence=0, heading="Addition")
    second = make_unit(
        "Multiplication requires Addition. Repeated addition, in fact.",
        sequence=1,
        heading="Multiplication",
    )
    candidates = [topic("Addition", [first]), topic("Multiplication", [second])]

    edges, _ = propose_dependencies(candidates, [first, second])

    assert len(edges) == 1
    assert edges[0].evidence_type is EvidenceType.EXPLICIT


# --- graph validation --------------------------------------------------------------


def test_a_topic_cannot_require_itself() -> None:
    kept, issues = validate_graph([edge("Joins", "Joins")])

    assert kept == []
    # Meaningless rather than interesting, so it goes without comment.
    assert issues == []


def test_a_cycle_is_found_and_reported_as_a_path() -> None:
    cycles = find_cycles(
        [edge("A", "B"), edge("B", "C"), edge("C", "A")]
    )

    assert len(cycles) == 1
    assert set(cycles[0]) == {"a", "b", "c"}


def test_a_cycle_is_broken_at_its_weakest_link_and_the_repair_is_declared() -> None:
    """A loop means a study plan with no starting point.

    Dropping the least-supported edge is the least destructive repair, and
    saying so is what stops it being a quiet rewrite of what the material said.
    """
    kept, issues = validate_graph(
        [
            edge("A", "B", confidence=0.9),
            edge("B", "C", confidence=0.9),
            edge("C", "A", confidence=0.4),
        ]
    )

    assert find_cycles(kept) == []
    assert len(kept) == 2
    assert issues and "dependency_cycle" in issues[0]
    assert "c -> a" in issues[0]


def test_an_acyclic_graph_is_left_untouched() -> None:
    kept, issues = validate_graph([edge("A", "B"), edge("B", "C")])

    assert len(kept) == 2
    assert issues == []


def test_the_same_pair_stated_twice_is_one_edge_carrying_both_citations() -> None:
    first = make_unit("Joins requires Tables.", sequence=0)
    second = make_unit("Joins builds on Tables.", sequence=1, locator=2)
    candidates = [
        topic("Joins", [first, second]),
        topic("Tables", [first, second]),
    ]

    edges, _ = propose_dependencies(candidates, [first, second])

    assert len(edges) == 1
    assert len(edges[0].source_refs) == 2


def test_nothing_is_proposed_for_a_course_with_no_topics() -> None:
    edges, issues = propose_dependencies([], [make_unit("Some text.")])

    assert edges == []
    assert issues == []
