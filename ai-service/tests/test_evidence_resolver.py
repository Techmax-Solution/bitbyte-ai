"""Evidence resolver tests.

These encode the product's central promise: the system knows when the uploaded
material cannot support an answer. Every case here is one the spec names as
mandatory, because each is a way a confident wrong answer gets produced.
"""

from uuid import uuid4

from app.retrieval.evidence import (
    Answerability,
    ReasonCode,
    SupportStatus,
    query_terms,
    resolve,
)
from app.retrieval.search import SearchResult


def result(
    text: str,
    locator: int = 1,
    locator_type: str = "page",
    reliability: str = "high",
    confidence: float = 0.98,
    material_type: str = "pdf",
    heading: str | None = None,
    provenance: str = "lecturer_source",
) -> SearchResult:
    return SearchResult(
        chunk_uuid=uuid4(),
        material_uuid=uuid4(),
        course_uuid=uuid4(),
        source_unit_uuids=[uuid4()],
        text=text,
        heading=heading,
        heading_path=heading,
        locator_type=locator_type,
        locator_values=[locator],
        score=0.9,
        extraction_confidence=confidence,
        reliability=reliability,
        provenance_type=provenance,
        material_type=material_type,
        word_count=len(text.split()),
    )


ADDITION = (
    "Addition\n1 + 1 = 2\nAddition combines two quantities into a single total. "
    "When one is added to one the result is two, the simplest case of combining "
    "quantities in arithmetic."
)


# --- query terms ----------------------------------------------------------------


def test_numeric_and_symbolic_terms_are_kept() -> None:
    """Dropping short tokens would empty every arithmetic and code query."""
    assert query_terms("What is 1 + 1?") == ["1", "+", "1"]
    assert "n^2" in query_terms("Is O(n^2) covered?")


def test_stopwords_are_removed() -> None:
    assert query_terms("What is the multiplication of numbers") == [
        "multiplication",
        "numbers",
    ]


# --- Test 1: supported ----------------------------------------------------------


def test_a_taught_fact_is_fully_supported() -> None:
    assessment = resolve("What is 1 + 1?", [result(ADDITION)])

    assert assessment.support_status is SupportStatus.FULLY_SUPPORTED
    assert assessment.answerability is Answerability.SUFFICIENT
    assert assessment.reason_code is ReasonCode.SUFFICIENT_EVIDENCE


# --- Test 2: unsupported topic --------------------------------------------------


def test_multiplication_is_unsupported_when_only_addition_is_taught() -> None:
    """The product's defining case.

    Retrieval will return the addition page because arithmetic vocabulary
    overlaps. Without this check that near-miss becomes a confident answer with
    a citation to a page that never mentions multiplication.
    """
    assessment = resolve("Explain multiplication", [result(ADDITION)])

    assert assessment.support_status is SupportStatus.UNSUPPORTED
    assert assessment.answerability is Answerability.INSUFFICIENT
    assert assessment.reason_code is ReasonCode.TOPIC_ABSENT
    assert not assessment.can_answer


def test_no_results_is_insufficient_not_an_error() -> None:
    assessment = resolve("Explain multiplication", [])

    assert assessment.answerability is Answerability.INSUFFICIENT
    assert assessment.reason_code is ReasonCode.NO_RESULTS


# --- Test 3 and 4: mention only -------------------------------------------------


def test_a_bare_category_heading_is_mention_only() -> None:
    """"Arithmetic Operations" names a topic; it does not enumerate one."""
    assessment = resolve(
        "What arithmetic operations are covered?",
        [result("Arithmetic Operations", heading="Arithmetic Operations")],
    )

    assert assessment.support_status is SupportStatus.MENTION_ONLY
    assert assessment.answerability is Answerability.INSUFFICIENT
    assert not assessment.can_answer


def test_a_week_heading_is_mention_not_teaching() -> None:
    assessment = resolve(
        "Teach me multiplication", [result("Week 3: Multiplication", heading="Week 3")]
    )

    assert assessment.support_status is SupportStatus.MENTION_ONLY
    assert assessment.reason_code is ReasonCode.MENTION_WITHOUT_EXPLANATION


def test_keyword_presence_alone_is_never_sufficient() -> None:
    """The easiest route to a confident wrong answer."""
    assessment = resolve(
        "Explain normalization", [result("Normalization", heading="Topics")]
    )

    assert assessment.answerability is Answerability.INSUFFICIENT


# --- Test 5: partial support ----------------------------------------------------


def test_partial_coverage_answers_what_is_supported_and_names_the_gap() -> None:
    source = (
        "Multiplication can be understood as repeated addition. Multiplying "
        "three by four means adding three to itself four times, which gives "
        "twelve as the product of the two numbers."
    )

    assessment = resolve(
        "Explain multiplication and show me how to multiply fractions",
        [result(source)],
    )

    assert assessment.support_status is SupportStatus.PARTIALLY_SUPPORTED
    assert assessment.answerability is Answerability.PARTIAL
    assert "fractions" in assessment.missing_aspects


# --- Test 6: outline scope versus teaching detail -------------------------------


def test_an_outline_proves_scope_but_does_not_teach() -> None:
    """A syllabus can say a topic is examinable; it cannot explain it."""
    outline = result(
        "Arithmetic Operations\n- Addition\n- Subtraction\n- Multiplication\n"
        "- Division",
        material_type="course_outline",
        heading="Course Outline",
    )

    scope = resolve("Is multiplication part of this course?", [outline])
    teaching = resolve("Teach me multiplication from my course materials", [outline])

    assert teaching.reason_code is ReasonCode.IN_SCOPE_NOT_TAUGHT
    assert teaching.answerability is Answerability.INSUFFICIENT
    # The scope question is answerable from the same source the teaching
    # question is not.
    assert scope.support_status is not SupportStatus.UNSUPPORTED


# --- Test 7: conflicting sources ------------------------------------------------


def test_conflicting_sources_are_surfaced_not_reconciled() -> None:
    """Silently choosing a winner manufactures certainty the sources lack."""
    assessment = resolve(
        "What is 1 + 1?",
        [
            result("The lecture states that 1 + 1 = 2 in standard arithmetic."),
            result("My notes say 1 + 1 = 3 which I should check.", locator=2),
        ],
    )

    assert assessment.support_status is SupportStatus.CONFLICTING
    assert assessment.reason_code is ReasonCode.SOURCES_DISAGREE
    assert len(assessment.conflicting) == 2


def test_agreeing_sources_are_not_flagged_as_conflicting() -> None:
    assessment = resolve(
        "What is 1 + 1?",
        [result(ADDITION), result("Recall that 1 + 1 = 2 as shown earlier.", 2)],
    )

    assert assessment.support_status is not SupportStatus.CONFLICTING


# --- Test 8: low confidence -----------------------------------------------------


def test_low_confidence_extraction_cannot_produce_a_confident_answer() -> None:
    """An answer built on bad OCR presents guesswork as course content."""
    assessment = resolve(
        "What is 1 + 1?",
        [result(ADDITION, reliability="low", confidence=0.35)],
    )

    assert assessment.support_status is SupportStatus.LOW_CONFIDENCE
    assert assessment.answerability is Answerability.INSUFFICIENT
    assert assessment.is_low_confidence


def test_reliable_sources_outweigh_unreliable_ones() -> None:
    assessment = resolve(
        "What is 1 + 1?",
        [
            result(ADDITION, reliability="low", confidence=0.3),
            result(ADDITION, locator=2, reliability="high", confidence=0.98),
        ],
    )

    assert assessment.support_status is SupportStatus.FULLY_SUPPORTED
