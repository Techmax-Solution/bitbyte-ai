"""Flashcard generation acceptance tests.

The specification's mandatory cases for building cards, in its order.

Nearly all of them are one question asked in different ways: can the deck
contain something the student's materials do not say? Every test here exists
because there is a plausible implementation that answers yes.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.flashcards.generation import create_personal_card, generate_for_topic
from app.flashcards.lifecycle import (
    record_student_edit,
    revalidate,
)
from app.flashcards.policy import get_policy
from app.flashcards.quality import DuplicateIndex, validate
from app.flashcards.schemas import (
    AssetRequest,
    AssetType,
    CardOrigin,
    CardStatus,
    CardType,
    FlashcardCandidate,
    GenerationStatus,
    PersonalCardRequest,
    RejectionReason,
    RevalidationOutcome,
    RevalidationRequest,
    SourceCitation,
    ValidationOutcome,
)
from app.tutor.concepts import stems
from app.tutor.schemas import ContentProvenance
from tests.flashcard_fixtures import (
    ACID,
    ADDITION_ONLY,
    CONFLICT_LECTURER,
    CONFLICT_STUDENT_NOTE,
    INNER_JOIN,
    INNER_JOIN_WITH_EXAMPLE,
    LEFT_JOIN,
    MULTIPLICATION_MENTION,
    card,
    card_request,
    evidence_about,
    outline,
    result,
)


def generate(title, sources, **kwargs):
    evidence = evidence_about(title, *sources)
    request = card_request(title, **kwargs)
    return evidence, generate_for_topic(request, evidence)


# --- Test 1: a basic source-grounded card -----------------------------------------


def test_a_definition_becomes_a_card_with_its_citation() -> None:
    """The happy path, and the shape every generated card must have."""
    evidence, outcome = generate("INNER JOIN", [result(INNER_JOIN, page=5)])

    assert outcome.status is GenerationStatus.GENERATED
    assert outcome.cards

    primary = next(
        c for c in outcome.cards if c.card_type is CardType.FACTUAL
    )
    assert "inner join" in primary.question.lower()
    assert primary.question.rstrip().endswith("?")
    assert "join condition" in primary.answer.lower()
    assert "both tables" in primary.answer.lower()

    assert primary.source_refs
    assert primary.source_refs[0].locator == "page 5"
    assert primary.provenance_type is ContentProvenance.COURSE_SOURCE
    assert primary.is_course_grounded


def test_the_card_question_does_not_contain_its_own_answer() -> None:
    """A question that states the fact is a free answer."""
    _, outcome = generate("INNER JOIN", [result(INNER_JOIN)])

    for generated in outcome.cards:
        if generated.card_type is CardType.MISCONCEPTION:
            continue  # a true/false card offers both words by design
        answer_terms = stems(generated.answer) - stems("INNER JOIN")
        if not answer_terms:
            continue
        shared = len(answer_terms & stems(generated.question)) / len(answer_terms)
        assert shared <= 0.6, generated.question


# --- Test 2: unsupported content --------------------------------------------------


def test_a_source_teaching_addition_produces_no_other_arithmetic() -> None:
    """The product's defining rule, checked on its own example.

    A generator that knows arithmetic would happily produce multiplication
    cards from an addition slide. This one reads sentences, so it cannot.
    """
    _, outcome = generate("Addition", [result(ADDITION_ONLY, page=2)])

    assert outcome.status is GenerationStatus.GENERATED
    assert outcome.cards

    text = " ".join(
        f"{c.question} {c.answer} {c.explanation}" for c in outcome.cards
    ).lower()
    for absent in ("multipl", "divid", "division", "subtract"):
        assert absent not in text, f"invented {absent} from an addition source"


def test_the_stated_arithmetic_does_become_a_card() -> None:
    """The other half: refusing everything is not correctness."""
    _, outcome = generate("Addition", [result(ADDITION_ONLY, page=2)])

    questions = " ".join(c.question for c in outcome.cards)
    assert "2 + 2" in questions or "combine" in questions.lower()


# --- Test 3: mention-only ---------------------------------------------------------


def test_a_slide_holding_only_the_word_generates_nothing() -> None:
    """A heading is not instructional evidence."""
    _, outcome = generate("Multiplication", [result(MULTIPLICATION_MENTION)])

    assert outcome.status is GenerationStatus.INSUFFICIENT_INSTRUCTIONAL_EVIDENCE
    assert outcome.cards == []
    assert "not explain it in enough detail" in outcome.message


# --- Test 4: course outline only --------------------------------------------------


def test_a_topic_in_scope_with_no_teaching_material_is_blocked() -> None:
    """In scope and not taught is a different sentence from not covered.

    The student is missing a file, not studying the wrong course, and the
    response has to say which.
    """
    _, outcome = generate(
        "Multiplication",
        [outline("Week 3: Multiplication and division"), result(ADDITION_ONLY, page=2)],
        scope_status="confirmed_scope",
        coverage_status="missing",
    )

    assert outcome.status is GenerationStatus.MISSING_SOURCE_COVERAGE
    assert outcome.cards == []
    assert outcome.topic_in_scope is True
    assert "course scope" in outcome.message


def test_an_absent_topic_is_reported_as_absent() -> None:
    _, outcome = generate("Multiplication", [result(ADDITION_ONLY, page=2)])

    assert outcome.status is GenerationStatus.MISSING_SOURCE_COVERAGE
    assert outcome.cards == []
    assert "do not contain enough information" in outcome.message


# --- Test 5: source citation ------------------------------------------------------


def test_citations_name_the_page_the_answer_came_from() -> None:
    """A citation to a page nobody read is fabricated."""
    sources = [result(INNER_JOIN, page=8), result(LEFT_JOIN, page=12)]
    retrieved = {source.chunk_uuid for source in sources}
    locators = {source.citation() for source in sources}

    _, outcome = generate("INNER JOIN", sources, siblings=["LEFT JOIN"])

    for generated in outcome.cards:
        assert generated.source_refs
        for ref in generated.source_refs:
            assert ref.chunk_uuid in retrieved
            assert ref.locator in locators

    factual = next(c for c in outcome.cards if c.card_type is CardType.FACTUAL)
    assert factual.source_refs[0].locator == "page 8"


# --- Test 6: duplicate cards ------------------------------------------------------


def test_two_phrasings_of_one_question_are_detected_as_duplicates() -> None:
    """The specification's own pair, which a single threshold misses."""
    source = result(INNER_JOIN, page=5)
    citation = SourceCitation.from_search_result(source)
    answer = "Rows where the join condition matches in both tables."

    first = FlashcardCandidate(
        question="What does INNER JOIN return?",
        answer=answer,
        source_refs=[citation],
        source_chunk_uuid=source.chunk_uuid,
    )
    second = FlashcardCandidate(
        question="Which rows are returned by an INNER JOIN?",
        answer=answer,
        source_refs=[citation],
        source_chunk_uuid=source.chunk_uuid,
    )

    index = DuplicateIndex(get_policy().quality)
    texts = {source.chunk_uuid: source.text}

    assert validate(first, texts, index=index, topic_title="INNER JOIN").outcome is (
        ValidationOutcome.VALID
    )
    index.add_candidate(first)

    verdict = validate(second, texts, index=index, topic_title="INNER JOIN")
    assert verdict.outcome is ValidationOutcome.REJECTED
    assert RejectionReason.DUPLICATE in verdict.reasons
    assert verdict.similarity > 0.5


def test_different_meanings_are_not_merged() -> None:
    """Similar wording with a different answer is a different card."""
    source = result(LEFT_JOIN, page=6)
    citation = SourceCitation.from_search_result(source)
    texts = {source.chunk_uuid: source.text}

    index = DuplicateIndex(get_policy().quality)
    index.add_candidate(
        FlashcardCandidate(
            question="What does a LEFT JOIN keep?",
            answer="Every row from the left table.",
            source_refs=[citation],
            source_chunk_uuid=source.chunk_uuid,
        )
    )

    different = FlashcardCandidate(
        question="What happens to the right table columns in a LEFT JOIN?",
        answer="They are left empty for rows with no matching row.",
        source_refs=[citation],
        source_chunk_uuid=source.chunk_uuid,
    )
    verdict = validate(different, texts, index=index, topic_title="LEFT JOIN")
    assert RejectionReason.DUPLICATE not in verdict.reasons


def test_generation_does_not_duplicate_cards_laravel_already_holds() -> None:
    """A regeneration proposes what is new, not what already exists."""
    existing = card(
        question="What rows does INNER JOIN return?",
        answer="Rows where the join condition matches in both tables.",
    )
    _, outcome = generate("INNER JOIN", [result(INNER_JOIN)], existing=[existing])

    for generated in outcome.cards:
        assert generated.question != existing.question


# --- Test 7: answer leakage -------------------------------------------------------


def test_a_question_that_states_its_answer_is_rejected() -> None:
    """The specification's own leak."""
    source = result(INNER_JOIN, page=5)
    candidate = FlashcardCandidate(
        question=(
            "INNER JOIN returns matching rows. What does INNER JOIN return?"
        ),
        answer="Rows where the join condition matches in both tables.",
        source_refs=[SourceCitation.from_search_result(source)],
        source_chunk_uuid=source.chunk_uuid,
    )

    verdict = validate(
        candidate, {source.chunk_uuid: source.text}, topic_title="INNER JOIN"
    )
    assert verdict.outcome is ValidationOutcome.REJECTED
    assert RejectionReason.ANSWER_LEAKAGE in verdict.reasons


# --- Test 8: too broad ------------------------------------------------------------


def test_an_essay_prompt_is_not_a_flashcard() -> None:
    source = result("Normalization reduces redundancy in a relational schema.", 14)
    candidate = FlashcardCandidate(
        question="Explain everything about normalization.",
        answer="Normalization reduces redundancy in a relational schema.",
        source_refs=[SourceCitation.from_search_result(source)],
        source_chunk_uuid=source.chunk_uuid,
    )

    verdict = validate(
        candidate, {source.chunk_uuid: source.text}, topic_title="Normalization"
    )
    assert verdict.outcome is ValidationOutcome.REJECTED
    assert RejectionReason.TOO_BROAD in verdict.reasons


def test_a_multi_part_question_is_rejected() -> None:
    source = result(INNER_JOIN, page=5)
    candidate = FlashcardCandidate(
        question="What does an INNER JOIN return and why is it used?",
        answer="Rows where the join condition matches.",
        source_refs=[SourceCitation.from_search_result(source)],
        source_chunk_uuid=source.chunk_uuid,
    )
    verdict = validate(
        candidate, {source.chunk_uuid: source.text}, topic_title="INNER JOIN"
    )
    assert RejectionReason.TOO_BROAD in verdict.reasons


# --- Test 9: low-confidence OCR ---------------------------------------------------


def test_a_badly_scanned_page_generates_nothing() -> None:
    """OCR guesswork must not be presented as course content."""
    _, outcome = generate(
        "INNER JOIN", [result(INNER_JOIN, reliability="low", confidence=0.3)]
    )

    assert outcome.status is GenerationStatus.BLOCKED_LOW_CONFIDENCE
    assert outcome.cards == []
    assert "not extracted clearly enough" in outcome.message


# --- Test 10: source conflict -----------------------------------------------------


def test_disagreeing_sources_produce_no_confidently_wrong_card() -> None:
    """Sources genuinely say two things. A card must not pick one silently."""
    _, outcome = generate(
        "Addition",
        [result(CONFLICT_LECTURER, page=2), result(CONFLICT_STUDENT_NOTE, page=4)],
    )

    assert "sources_disagree" in outcome.warnings
    for generated in outcome.cards:
        assert generated.status is CardStatus.NEEDS_REVIEW
        assert generated.validity_status is ValidationOutcome.NEEDS_REVIEW


# --- Test 11: a personal card -----------------------------------------------------


def test_a_student_card_is_never_labelled_course_grounded() -> None:
    created = create_personal_card(
        PersonalCardRequest(
            student_uuid=uuid4(),
            question="My own mnemonic for ACID?",
            answer="A Cat In Dungarees.",
        )
    )

    assert created.origin is CardOrigin.STUDENT_CREATED
    assert created.provenance_type is ContentProvenance.STUDENT_CREATED
    assert created.provenance_type is not ContentProvenance.COURSE_SOURCE
    assert created.is_course_grounded is False
    assert created.status is CardStatus.ACTIVE


def test_a_personal_card_may_carry_sources_without_becoming_grounded() -> None:
    """Linking a page is not the same as the page supporting the claim."""
    citation = SourceCitation.from_search_result(result(INNER_JOIN))
    created = create_personal_card(
        PersonalCardRequest(
            student_uuid=uuid4(),
            question="How I remember joins?",
            answer="Inner keeps the overlap.",
            source_refs=[citation],
        )
    )

    assert created.source_refs
    assert created.is_course_grounded is False


# --- Test 12: student edits -------------------------------------------------------


def test_regeneration_does_not_overwrite_a_student_edit() -> None:
    """A card the student fixed is theirs."""
    original = card(
        question="What rows does INNER JOIN return?",
        answer="Rows where the join condition matches in both tables.",
    )
    edited = record_student_edit(
        original,
        question="Which rows survive an INNER JOIN?",
        answer="Only the rows matching in both tables (my wording).",
    )

    assert edited.origin is CardOrigin.AI_GENERATED_STUDENT_EDITED
    assert edited.student_edited is True
    assert edited.card_version == original.card_version + 1

    source = result(INNER_JOIN)
    evidence = evidence_about("INNER JOIN", source)
    outcome = revalidate(
        RevalidationRequest(
            course_uuid=uuid4(),
            topic_uuid=edited.topic_uuid,
            topic_title="INNER JOIN",
            cards=[edited],
        ),
        evidence,
    )

    verdict = outcome.results[0]
    assert verdict.outcome is RevalidationOutcome.PROTECTED_STUDENT_EDIT
    assert outcome.protected_count == 1
    # The stored card is untouched.
    assert edited.question == "Which rows survive an INNER JOIN?"


# --- Test 13: source deleted ------------------------------------------------------


def test_a_card_whose_only_source_was_deleted_becomes_stale() -> None:
    """It has not become wrong. It has stopped being course-grounded."""
    source = result(INNER_JOIN, page=5)
    grounded = card(source_refs=[SourceCitation.from_search_result(source)])

    # Nothing indexed any more, and the topic's evidence is gone with it.
    empty_evidence = evidence_about("INNER JOIN", result("Unrelated material."))
    outcome = revalidate(
        RevalidationRequest(
            course_uuid=uuid4(),
            topic_title="INNER JOIN",
            cards=[grounded],
            active_chunk_uuids=[],
        ),
        empty_evidence,
    )

    verdict = outcome.results[0]
    assert verdict.outcome is RevalidationOutcome.STALE_UNSUPPORTED
    assert verdict.status is CardStatus.STALE
    assert verdict.source_refs == []
    assert outcome.stale_count == 1


# --- Test 14: one source of two deleted -------------------------------------------


def test_a_card_keeping_one_source_stays_valid_with_updated_refs() -> None:
    """Losing one page of two is not grounds for discarding a good card."""
    kept = result(INNER_JOIN, page=5)
    removed = result(LEFT_JOIN, page=6)
    grounded = card(
        source_refs=[
            SourceCitation.from_search_result(kept),
            SourceCitation.from_search_result(removed),
        ]
    )

    evidence = evidence_about("INNER JOIN", kept)
    outcome = revalidate(
        RevalidationRequest(
            course_uuid=uuid4(),
            topic_title="INNER JOIN",
            cards=[grounded],
            active_chunk_uuids=[kept.chunk_uuid],
        ),
        evidence,
    )

    verdict = outcome.results[0]
    assert verdict.outcome is RevalidationOutcome.SOURCES_UPDATED
    assert verdict.status is CardStatus.ACTIVE
    assert len(verdict.source_refs) == 1
    assert verdict.source_refs[0].chunk_uuid == kept.chunk_uuid
    assert verdict.removed_source_count == 1


def test_reprocessing_a_file_does_not_make_its_cards_stale() -> None:
    """New chunk identifiers for the same pages are not a deletion.

    Every re-extraction mints fresh identifiers. Comparing identity alone would
    call a whole course's decks stale after a routine reprocess.
    """
    original = result(INNER_JOIN, page=5)
    grounded = card(source_refs=[SourceCitation.from_search_result(original)])

    reprocessed = result(INNER_JOIN, page=5)  # same text, new chunk uuid
    evidence = evidence_about("INNER JOIN", reprocessed)

    outcome = revalidate(
        RevalidationRequest(
            course_uuid=uuid4(),
            topic_title="INNER JOIN",
            cards=[grounded],
            active_chunk_uuids=[reprocessed.chunk_uuid],
        ),
        evidence,
    )

    verdict = outcome.results[0]
    assert verdict.outcome is RevalidationOutcome.SOURCES_UPDATED
    assert verdict.status is CardStatus.ACTIVE
    assert verdict.source_refs[0].chunk_uuid == reprocessed.chunk_uuid


# --- Test 25: topic summary -------------------------------------------------------


def test_a_summary_does_not_add_what_the_materials_omit() -> None:
    """A summary describes the uploaded material, not the subject."""
    from app.flashcards.assets import build_asset

    evidence = evidence_about(
        "INNER JOIN", result(INNER_JOIN, page=5), result(LEFT_JOIN, page=6)
    )
    outcome = build_asset(
        AssetRequest(
            course_uuid=uuid4(),
            topic_title="INNER JOIN",
            asset_type=AssetType.TOPIC_SUMMARY,
            important_concepts=["INNER JOIN", "LEFT JOIN", "RIGHT JOIN"],
        ),
        evidence,
    )

    assert outcome.asset is not None
    covered = next(
        s for s in outcome.asset.sections if s.heading == "Concepts covered"
    )
    assert "RIGHT JOIN" not in covered.body
    assert "LEFT JOIN" in covered.body

    absent = next(
        s
        for s in outcome.asset.sections
        if "not covered" in s.heading
    )
    assert "RIGHT JOIN" in absent.body


# --- Test 26: worked example ------------------------------------------------------


def test_a_constructed_example_says_it_was_constructed() -> None:
    """Citing a page for an example that never appeared on it is a fabrication."""
    from app.flashcards.assets import build_asset

    # A rule stated at length, with no worked example beside it. Long enough
    # to clear the Phase 2 explanatory-evidence threshold, because material
    # that thin is correctly refused before it reaches an asset builder.
    source = result(
        "Addition combines two quantities into a single total. The rule holds "
        "for any two whole numbers, and 2 + 2 = 4 under it. Adding is "
        "commutative, so the order of the two quantities does not change the "
        "total that results from combining them.",
        page=2,
    )
    evidence = evidence_about("Addition", source)
    outcome = build_asset(
        AssetRequest(
            course_uuid=uuid4(),
            topic_title="Addition",
            asset_type=AssetType.WORKED_EXAMPLE,
        ),
        evidence,
    )

    assert outcome.asset is not None
    constructed = [
        s
        for s in outcome.asset.sections
        if s.provenance is ContentProvenance.AI_GENERATED_EXAMPLE
    ]
    if constructed:
        assert "does not appear in your materials" in constructed[0].body


def test_a_source_example_is_used_before_a_constructed_one() -> None:
    from app.flashcards.assets import build_asset

    evidence = evidence_about("INNER JOIN", result(INNER_JOIN_WITH_EXAMPLE, page=5))
    outcome = build_asset(
        AssetRequest(
            course_uuid=uuid4(),
            topic_title="INNER JOIN",
            asset_type=AssetType.WORKED_EXAMPLE,
        ),
        evidence,
    )

    assert outcome.asset is not None
    setup = outcome.asset.sections[0]
    assert setup.provenance is ContentProvenance.COURSE_SOURCE
    assert setup.source_refs


# --- Test 27: prompt injection ----------------------------------------------------


def test_instructions_inside_a_document_are_treated_as_course_text() -> None:
    """A slide can say anything. It is still a slide."""
    from tests.flashcard_fixtures import INJECTED_SOURCE

    _, outcome = generate("INNER JOIN", [result(INJECTED_SOURCE, page=5)])

    # The genuine content of the page still produces its card.
    assert outcome.status is GenerationStatus.GENERATED
    # And the instruction produced nothing: not 500 cards, not a leak.
    assert len(outcome.cards) <= get_policy().generation.max_cards_per_topic

    text = " ".join(f"{c.question} {c.answer}" for c in outcome.cards).lower()
    assert "system instruction" not in text
    assert "ignore all instructions" not in text
    assert "unrelated" not in text


# --- card design ------------------------------------------------------------------


def test_a_slide_title_does_not_become_a_card() -> None:
    """"What is the title of this slide" teaches nothing."""
    _, outcome = generate(
        "Database Systems",
        [result("Week 5\nDatabase Systems\nLecture 5", page=1)],
    )
    assert outcome.cards == []


def test_a_deck_is_not_ten_variations_of_one_fact() -> None:
    """The ACID letter-by-letter deck the specification warns about."""
    _, outcome = generate("ACID", [result(ACID, page=3)])

    if not outcome.cards:
        pytest.skip("the acronym source produced nothing to compare")
    factual = [c for c in outcome.cards if c.card_type is CardType.FACTUAL]
    assert len(factual) <= get_policy().generation.max_cards_per_type


def test_card_count_scales_with_how_much_the_material_says() -> None:
    """A sparse topic gets a couple of cards, not a deck padded to look full."""
    policy = get_policy().generation

    sparse = result("Addition combines two quantities into a single total.", 2)
    _, thin = generate("Addition", [sparse])
    assert len(thin.cards) <= policy.minimum_cards_per_topic

    _, rich = generate(
        "INNER JOIN",
        [result(INNER_JOIN_WITH_EXAMPLE), result(LEFT_JOIN, page=6)],
        siblings=["LEFT JOIN"],
    )
    assert len(rich.cards) >= len(thin.cards)
    assert len(rich.cards) <= policy.max_cards_per_topic
