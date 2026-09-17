"""Coverage assessment.

Coverage answers whether a topic can be *learned* from the uploaded material,
which is a different question from whether it is on the course. These tests
protect that separation, and the judgement that makes it work: teaching is
measured by the kinds of explanation present, never by how much text there is.

Pure functions over hand-built results, so none of this needs a database.
"""

from uuid import UUID, uuid4

from app.course_intelligence.coverage import assess_coverage, partition_evidence
from app.course_intelligence.schemas import CoverageStatus, ScopeStatus
from app.course_intelligence.signals import SignalKind, detect_signals
from app.retrieval.search import SearchResult

MATERIAL = uuid4()
OTHER_MATERIAL = uuid4()


def result(
    text: str,
    heading: str | None = None,
    material_uuid: UUID | None = None,
    material_type: str = "pdf",
    reliability: str = "high",
    confidence: float = 0.98,
    content_type: str = "paragraph",
) -> SearchResult:
    return SearchResult(
        chunk_uuid=uuid4(),
        material_uuid=material_uuid or MATERIAL,
        course_uuid=uuid4(),
        source_unit_uuids=[uuid4()],
        text=text,
        heading=heading,
        heading_path=heading,
        locator_type="page",
        locator_values=[1],
        score=0.9,
        extraction_confidence=confidence,
        reliability=reliability,
        material_type=material_type,
        content_type=content_type,
        word_count=len(text.split()),
    )


TAUGHT = "Multiplication is repeated addition. 4 x 3 = 4 + 4 + 4 = 12."


# --- scope evidence is not teaching evidence ------------------------------------


def test_a_syllabus_alone_leaves_a_topic_uncovered() -> None:
    """The mandatory outline case.

    A syllabus proves a topic is on the course. It proves nothing about whether
    the student can learn it, and counting it as coverage would mark every
    declared topic as covered the moment it was declared.
    """
    outline = result(
        "Arithmetic Operations - Multiplication",
        heading="Course Outline",
        material_type="course_outline",
    )

    assessment = assess_coverage(
        "multiplication", [outline], ScopeStatus.CONFIRMED_SCOPE
    )

    assert assessment.status is CoverageStatus.MISSING
    assert not assessment.is_teachable
    assert "outline lists this topic" in assessment.explanation


def test_scope_and_teaching_evidence_are_separated() -> None:
    outline = result(
        "Topics: joins", heading="Syllabus", material_type="course_outline"
    )
    lecture = result("An inner join matches rows.", heading="Joins")

    scope, teaching = partition_evidence([outline, lecture])

    assert scope == [outline]
    assert teaching == [lecture]


def test_a_neighbouring_page_is_not_evidence_about_this_topic() -> None:
    """Found by the database-backed test, invisible to hand-built results.

    Retrieval ranks by similarity, so a query for Subtraction happily returns
    the page teaching Addition. Counting that as evidence reported a syllabus
    topic as mentioned when nothing in the materials names it, which is the
    difference between telling a student to go and find material and letting
    them believe they already have it.
    """
    addition = result(
        "Addition is combining two numbers. For example 1 + 1 = 2.",
        heading="Addition",
    )

    assessment = assess_coverage(
        "subtraction", [addition], ScopeStatus.CONFIRMED_SCOPE
    )

    assert assessment.status is CoverageStatus.MISSING


def test_a_topic_with_no_evidence_at_all_is_missing() -> None:
    assessment = assess_coverage("multiplication", [])

    assert assessment.status is CoverageStatus.MISSING


# --- mention versus explanation -------------------------------------------------


def test_a_week_heading_is_mention_only() -> None:
    """Naming a topic is not teaching it."""
    assessment = assess_coverage(
        "multiplication", [result("Week 3: Multiplication", heading="Week 3")]
    )

    assert assessment.status is CoverageStatus.MENTION_ONLY
    assert not assessment.is_teachable


def test_volume_alone_never_becomes_coverage() -> None:
    """Fifty passing references still explain nothing.

    The spec is explicit that a long document can be poorly covered while two
    concise slides are adequate, so the measure cannot be word count.
    """
    padding = result("We will cover multiplication later. " * 30, heading="Plan")

    assessment = assess_coverage("multiplication", [padding])

    assert assessment.status is CoverageStatus.MENTION_ONLY
    assert padding.word_count > 100


def test_a_short_definition_with_an_example_is_teachable() -> None:
    """The mandatory explanatory case.

    Eleven words, below the twenty-five the Phase 2 resolver requires before it
    will call something an explanation. A definition plus a worked example
    teaches the topic regardless of length.
    """
    assessment = assess_coverage(
        "multiplication", [result(TAUGHT, heading="Multiplication")]
    )

    assert assessment.is_teachable
    assert assessment.status in {CoverageStatus.ADEQUATE, CoverageStatus.STRONG}


# --- depth, not volume ----------------------------------------------------------


def test_material_taught_from_several_angles_and_sources_is_strong() -> None:
    assessment = assess_coverage(
        "inner join",
        [
            result(
                "An inner join is an operation returning matching rows. "
                "For example SELECT a FROM t.",
                heading="Inner Join",
            ),
            result(
                "Unlike a left join it drops unmatched rows, because only "
                "pairs survive.",
                heading="Inner Join",
                material_uuid=OTHER_MATERIAL,
            ),
        ],
    )

    assert assessment.status is CoverageStatus.STRONG


def test_one_thorough_source_is_adequate_not_strong() -> None:
    """Strong requires corroboration, not just a well-written page."""
    assessment = assess_coverage(
        "multiplication", [result(TAUGHT, heading="Multiplication")]
    )

    assert assessment.status is CoverageStatus.ADEQUATE


def test_a_definition_without_an_example_is_limited() -> None:
    """Knowing what something is, without ever seeing it used."""
    assessment = assess_coverage(
        "normalization",
        [
            result(
                "Normalization is a process applied to relational schemas.",
                heading="Normalization",
            )
        ],
    )

    assert assessment.status is CoverageStatus.LIMITED
    assert "worked example" in assessment.missing_aspects


def test_depth_counts_kinds_of_teaching_not_occurrences() -> None:
    """The decision that stops volume masquerading as quality."""
    repeated = detect_signals(
        "joins", [result("Joins are useful. " * 40, heading="Joins")]
    )
    varied = detect_signals(
        "joins",
        [
            result(
                "A join is an operation. For example SELECT a FROM t. "
                "Unlike a filter, it combines rows, because pairs match.",
                heading="Joins",
            )
        ],
    )

    assert varied.depth > repeated.depth


def test_a_worked_calculation_counts_as_an_example() -> None:
    """No cue word is needed: showing the working is the example."""
    signals = detect_signals(
        "multiplication", [result(TAUGHT, heading="Multiplication")]
    )

    assert SignalKind.EXEMPLIFIES in signals.kinds


def test_teaching_is_not_credited_from_unrelated_passages() -> None:
    """A chunk retrieved on similarity must not lend its examples elsewhere."""
    unrelated = result(
        "Photosynthesis is a process. For example, light becomes sugar.",
        heading="Biology",
    )

    signals = detect_signals("multiplication", [unrelated])

    assert signals.depth == 0


# --- reliability and conflict ---------------------------------------------------


def test_badly_extracted_material_cannot_produce_confident_coverage() -> None:
    """A lesson built on OCR guesswork would present it as course content."""
    assessment = assess_coverage(
        "multiplication",
        [
            result(
                TAUGHT,
                heading="Multiplication",
                reliability="low",
                confidence=0.35,
            )
        ],
    )

    assert assessment.status is CoverageStatus.LOW_CONFIDENCE
    assert not assessment.is_teachable


def test_disagreeing_sources_are_surfaced_not_reconciled() -> None:
    """Choosing a winner would manufacture certainty the material lacks."""
    assessment = assess_coverage(
        "addition",
        [
            result("The lecture states that 1 + 1 = 2.", heading="Addition"),
            result(
                "My notes say 1 + 1 = 3.",
                heading="Addition",
                material_uuid=OTHER_MATERIAL,
            ),
        ],
    )

    assert assessment.status is CoverageStatus.CONFLICTING
    assert len(assessment.conflicting_refs) == 2


def test_agreeing_sources_are_not_flagged_as_conflicting() -> None:
    assessment = assess_coverage(
        "addition",
        [
            result("Addition is combining. 1 + 1 = 2.", heading="Addition"),
            result(
                "Recall addition: 1 + 1 = 2 as shown.",
                heading="Addition",
                material_uuid=OTHER_MATERIAL,
            ),
        ],
    )

    assert assessment.status is not CoverageStatus.CONFLICTING


# --- citations ------------------------------------------------------------------


def test_coverage_carries_the_evidence_it_judged() -> None:
    """A coverage claim must be inspectable, not asserted."""
    assessment = assess_coverage(
        "multiplication", [result(TAUGHT, heading="Multiplication")]
    )

    assert assessment.supporting_refs
    assert assessment.supporting_refs[0].locator == "page 1"
    assert assessment.supporting_refs[0].excerpt
