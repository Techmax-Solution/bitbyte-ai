"""Structure-aware chunking tests.

The rules that matter: chunking joins evidence but never creates it, a chunk
never spans two materials, and every locator it drew on is preserved.
"""

from uuid import uuid4

from app.core.enums import MaterialType, ProvenanceType
from app.documents.source_units import (
    ContentType,
    ExtractionMethod,
    LocatorType,
    SourceUnit,
    content_hash,
    measure,
)
from app.retrieval.chunking import MAX_CHARS, chunk_source_units


def make_unit(
    text: str,
    sequence: int = 0,
    locator: int | None = 1,
    heading: str | None = None,
    course=None,
    material=None,
    content_type: ContentType = ContentType.PARAGRAPH,
    confidence: float = 0.98,
    method: ExtractionMethod = ExtractionMethod.NATIVE,
    material_type: MaterialType = MaterialType.PDF,
    locator_type: LocatorType = LocatorType.PAGE,
) -> SourceUnit:
    return SourceUnit(
        material_uuid=material or uuid4(),
        course_uuid=course or uuid4(),
        material_type=material_type,
        locator_type=locator_type,
        locator_value=locator,
        heading=heading,
        heading_path=heading,
        raw_text=text,
        normalized_text=text,
        content_type=content_type,
        sequence=sequence,
        extraction_method=method,
        extraction_confidence=confidence,
        statistics=measure(text),
        content_hash=content_hash(text),
    )


# --- chunking joins evidence, never creates it ----------------------------------


def test_sparse_material_is_not_enriched() -> None:
    """A bare heading stays a bare heading.

    Enriching it into assumed subtopics would make the vector claim coverage the
    document does not have, which is the failure this whole layer prevents.
    """
    drafts = chunk_source_units([make_unit("Arithmetic Operations")])

    assert len(drafts) == 1
    assert drafts[0].text == "Arithmetic Operations"
    for absent in ("addition", "subtraction", "multiplication", "division"):
        assert absent not in drafts[0].text.lower()


def test_an_addition_example_stays_exactly_itself() -> None:
    drafts = chunk_source_units([make_unit("Addition\n1 + 1 = 2")])

    assert drafts[0].text == "Addition\n1 + 1 = 2"
    assert "multiplication" not in drafts[0].text.lower()


def test_embedding_text_adds_only_document_structure() -> None:
    """Structural metadata may help retrieval; academic content may not."""
    draft = chunk_source_units([make_unit("1 + 1 = 2", heading="Addition")])[0]
    embedding_text = draft.embedding_text()

    assert "Addition" in embedding_text
    assert "1 + 1 = 2" in embedding_text
    assert "subtraction" not in embedding_text.lower()


# --- provenance -----------------------------------------------------------------


def test_chunks_never_span_two_materials() -> None:
    """Merging across files would produce a citation pointing at two sources."""
    first, second = uuid4(), uuid4()
    course = uuid4()
    units = [
        make_unit("Short text one.", sequence=0, course=course, material=first),
        make_unit("Short text two.", sequence=1, course=course, material=second),
    ]

    drafts = chunk_source_units(units)

    assert len(drafts) == 2
    assert {d.material_uuid for d in drafts} == {first, second}


def test_a_merged_chunk_keeps_every_locator() -> None:
    """Content drawn from slides 4 and 5 must cite both."""
    course, material = uuid4(), uuid4()
    units = [
        make_unit(
            "Addition",
            sequence=0,
            locator=4,
            heading="Arithmetic",
            course=course,
            material=material,
            locator_type=LocatorType.SLIDE,
        ),
        make_unit(
            "1 + 1 = 2",
            sequence=1,
            locator=5,
            heading="Arithmetic",
            course=course,
            material=material,
            locator_type=LocatorType.SLIDE,
        ),
    ]

    drafts = chunk_source_units(units)

    assert len(drafts) == 1
    assert drafts[0].locator_values == [4, 5]


def test_chunks_record_their_source_units() -> None:
    """Re-chunking must be possible without re-reading the original file."""
    course, material = uuid4(), uuid4()
    units = [
        make_unit(
            "Text one.", sequence=0, heading="H", course=course, material=material
        ),
        make_unit(
            "Text two.", sequence=1, heading="H", course=course, material=material
        ),
    ]

    drafts = chunk_source_units(units)

    assert set(drafts[0].source_unit_uuids) == {u.uuid for u in units}


def test_units_under_different_headings_stay_apart() -> None:
    """Unrelated sections must not be packed together to fill a token budget."""
    course, material = uuid4(), uuid4()
    units = [
        make_unit("Addition content.", sequence=0, heading="Addition",
                  course=course, material=material),
        make_unit("Subtraction content.", sequence=1, heading="Subtraction",
                  course=course, material=material),
    ]

    drafts = chunk_source_units(units)

    assert len(drafts) == 2


def test_non_adjacent_units_are_not_merged() -> None:
    course, material = uuid4(), uuid4()
    units = [
        make_unit("First.", sequence=0, heading="H", course=course, material=material),
        make_unit("Third.", sequence=5, heading="H", course=course, material=material),
    ]

    assert len(chunk_source_units(units)) == 2


# --- size and structure ---------------------------------------------------------


def test_oversized_units_are_split_within_the_ceiling() -> None:
    long_text = "This sentence describes a join operation in detail. " * 80
    drafts = chunk_source_units([make_unit(long_text)])

    assert len(drafts) > 1
    assert all(d.character_count <= MAX_CHARS + 200 for d in drafts)


def test_tables_are_not_merged_with_prose() -> None:
    """Splitting or diluting a table makes it useless as evidence."""
    course, material = uuid4(), uuid4()
    units = [
        make_unit("Intro prose.", sequence=0, heading="H",
                  course=course, material=material),
        make_unit("A | B\nC | D", sequence=1, heading="H",
                  course=course, material=material,
                  content_type=ContentType.TABLE),
    ]

    drafts = chunk_source_units(units)

    assert len(drafts) == 2


def test_empty_units_are_skipped() -> None:
    assert chunk_source_units([make_unit("   ")]) == []


def test_no_units_produces_no_chunks() -> None:
    assert chunk_source_units([]) == []


# --- reliability carried through ------------------------------------------------


def test_a_merged_chunk_takes_the_weakest_confidence() -> None:
    """A chunk is only as trustworthy as its least reliable evidence."""
    course, material = uuid4(), uuid4()
    units = [
        make_unit("Reliable text.", sequence=0, heading="H", confidence=0.99,
                  course=course, material=material),
        make_unit("Doubtful text.", sequence=1, heading="H", confidence=0.42,
                  course=course, material=material),
    ]

    drafts = chunk_source_units(units)

    assert drafts[0].confidence == 0.42


def test_ocr_provenance_survives_merging() -> None:
    course, material = uuid4(), uuid4()
    units = [
        make_unit("Native text.", sequence=0, heading="H",
                  course=course, material=material),
        make_unit("Scanned text.", sequence=1, heading="H",
                  course=course, material=material,
                  method=ExtractionMethod.OCR),
    ]

    drafts = chunk_source_units(units)

    assert drafts[0].extraction_method == "ocr"


def test_provenance_comes_from_the_caller() -> None:
    drafts = chunk_source_units(
        [make_unit("Some text.")], ProvenanceType.STUDENT_SOURCE
    )

    assert drafts[0].provenance_type is ProvenanceType.STUDENT_SOURCE
