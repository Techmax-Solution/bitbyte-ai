"""Pipeline tests: a real file through the real job queue into source units.

Source units are the faithful record of the document; retrieval chunks are
derived from them. The boundary matters: a chunking change must never require
re-reading the original file.
"""

from pathlib import Path
from uuid import uuid4

import pytest

from app.core.enums import (
    JobState,
    JobType,
    MaterialType,
    ProcessingState,
    ProvenanceType,
)
from app.documents.pipeline import (
    file_hash,
    process_and_describe,
    process_material,
    summarise,
    to_chunks,
)
from app.documents.source_units import ExtractionMethod, LocatorType
from app.jobs import handlers  # noqa: F401 - registers the handler
from app.jobs.store import InMemoryJobStore
from app.jobs.worker import run_worker
from tests.test_job_queue import make_job

PDFS = Path(__file__).parent / "fixtures" / "pdfs"
DECKS = Path(__file__).parent / "fixtures" / "pptx"
DOCS = Path(__file__).parent / "fixtures" / "docx"


@pytest.fixture(scope="module", autouse=True)
def ensure_fixtures() -> None:
    for marker, module in [
        (PDFS / "arithmetic_minimal.pdf", "make_pdfs"),
        (DECKS / "week_05_slides.pptx", "make_pptx"),
        (DOCS / "lecture_notes.docx", "make_docx"),
    ]:
        if not marker.exists():
            __import__(f"tests.fixtures.{module}", fromlist=["main"]).main()


@pytest.fixture
def store() -> InMemoryJobStore:
    return InMemoryJobStore()


def process(path: Path, material_type: MaterialType):
    return process_material(
        data=path.read_bytes(),
        material_type=material_type,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )


# --- source fidelity: the critical acceptance test ------------------------------


def test_extraction_adds_nothing_the_document_does_not_contain() -> None:
    """Phase 1 records what the document says, never what a model knows.

    A slide teaching addition with one example must not acquire subtraction,
    multiplication or division. Those are inference and belong to Course
    Intelligence, labelled there as inference.
    """
    units, _ = process(PDFS / "arithmetic_minimal.pdf", MaterialType.PDF)
    text = " ".join(u.normalized_text for u in units).lower()

    assert "addition" in text
    assert "1 + 1 = 2" in text
    for absent in ("subtraction", "multiplication", "division"):
        assert absent not in text, f"extraction invented {absent!r}"


def test_a_bare_heading_is_not_decomposed_into_subtopics() -> None:
    """Arithmetic Operations must stay exactly that."""
    units, _ = process(PDFS / "arithmetic_heading.pdf", MaterialType.PDF)
    text = " ".join(u.normalized_text for u in units).lower()

    assert "arithmetic operations" in text
    for absent in ("addition", "subtraction", "multiplication", "division"):
        assert absent not in text, f"extraction invented {absent!r}"


def test_mathematical_notation_is_preserved_exactly() -> None:
    units, _ = process(PDFS / "arithmetic_minimal.pdf", MaterialType.PDF)

    assert "1 + 1 = 2" in " ".join(u.normalized_text for u in units)


# --- source unit provenance -----------------------------------------------------


def test_source_units_are_traceable_to_their_material() -> None:
    course, material = uuid4(), uuid4()

    units, _ = process_material(
        data=(PDFS / "lecture_05_sql_joins.pdf").read_bytes(),
        material_type=MaterialType.PDF,
        course_uuid=course,
        material_uuid=material,
    )

    page_six = next(u for u in units if u.locator_value == 6)
    assert page_six.material_uuid == material
    assert page_six.course_uuid == course
    assert page_six.citation() == "page 6"
    assert "inner join" in page_six.normalized_text.lower()


def test_pdf_units_locate_by_page() -> None:
    units, _ = process(PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF)

    assert all(u.locator_type is LocatorType.PAGE for u in units)
    assert [u.locator_value for u in units] == [1, 2, 3, 4, 5, 6, 7, 8]


def test_pptx_units_locate_by_slide() -> None:
    units, _ = process(DECKS / "week_05_slides.pptx", MaterialType.PPTX)
    slide_four = next(u for u in units if u.locator_value == 4)

    assert slide_four.locator_type is LocatorType.SLIDE
    assert slide_four.citation() == "slide 4"


def test_docx_units_locate_by_heading_not_a_fabricated_page() -> None:
    """A Word file has no pages, so claiming one would fabricate a citation."""
    units, _ = process(DOCS / "lecture_notes.docx", MaterialType.DOCX)
    inner = next(u for u in units if "Inner Joins" in (u.heading_path or ""))

    assert inner.locator_type is LocatorType.SECTION
    assert inner.locator_value is None
    assert "Inner Joins" in inner.citation()


def test_units_keep_their_document_order() -> None:
    units, _ = process(PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF)

    assert [u.sequence for u in units] == list(range(len(units)))


def test_units_record_the_extractor_version() -> None:
    """Content extracted by different versions must stay distinguishable."""
    units, document = process(PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF)

    assert all(u.extractor_version for u in units)
    assert document.extractor_version == units[0].extractor_version


def test_units_keep_both_raw_and_normalised_text() -> None:
    """Keeping the original means a normalisation bug stays diagnosable."""
    units, _ = process(PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF)

    assert all(u.raw_text for u in units)
    assert all(u.normalized_text for u in units)


# --- document summary -----------------------------------------------------------


def test_summary_reports_gaps_by_name_and_reason() -> None:
    _, document, result = process_and_describe(
        data=(PDFS / "partial_scan.pdf").read_bytes(),
        material_type=MaterialType.PDF,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )

    summary = summarise(document, result)
    assert summary["processing_status"] == "partial"
    assert summary["failed_locators"] == [2, 3]
    assert len(summary["gap_descriptions"]) == 2


def test_summary_separates_extraction_quality_from_content_amount() -> None:
    """A confidently-read slide may still hold almost no content."""
    _, document, result = process_and_describe(
        data=(DECKS / "week_05_slides.pptx").read_bytes(),
        material_type=MaterialType.PPTX,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )

    summary = summarise(document, result)
    assert summary["overall_extraction_confidence"] > 0.9
    assert summary["statistics"]["word_count"] > 0
    assert "text_density" in summary


def test_file_hash_supports_duplicate_detection() -> None:
    data = (PDFS / "lecture_05_sql_joins.pdf").read_bytes()

    assert file_hash(data) == file_hash(data)
    assert file_hash(data) != file_hash(data + b"x")


def test_ocr_and_native_extraction_are_distinguishable() -> None:
    units, document = process(PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF)

    assert document.native_extraction_used
    assert not document.ocr_used
    assert all(u.extraction_method is ExtractionMethod.NATIVE for u in units)


# --- derived chunks -------------------------------------------------------------


def test_chunks_derive_from_source_units_and_stay_citable() -> None:
    units, _ = process(PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF)
    chunks = to_chunks(units)

    assert chunks
    assert all(c.source.page_or_slide for c in chunks)
    assert all(c.content_hash for c in chunks)


def test_chunks_record_which_source_unit_they_came_from() -> None:
    """Chunking must be re-runnable without re-reading the original file."""
    units, _ = process(PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF)
    chunks = to_chunks(units)

    unit_uuids = {str(u.uuid) for u in units}
    assert all(c.metadata["source_unit_uuid"] in unit_uuids for c in chunks)


def test_provenance_comes_from_the_caller_not_the_file() -> None:
    """The file cannot say whose material it is; Laravel must."""
    units, _ = process(PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF)
    chunks = to_chunks(units, ProvenanceType.STUDENT_SOURCE)

    assert all(
        c.source.provenance_type is ProvenanceType.STUDENT_SOURCE for c in chunks
    )


# --- through the job queue ------------------------------------------------------


def _run(store: InMemoryJobStore, path: Path, material_type: str):
    job = make_job(
        JobType.DOCUMENT_PROCESSING,
        material_uuid=str(uuid4()),
        material_type=material_type,
        file_path=str(path),
    )
    store.enqueue(job)
    run_worker(store, max_jobs=5)
    return store.get(job.job_uuid)


def test_clean_pdf_succeeds_through_the_queue(store: InMemoryJobStore) -> None:
    finished = _run(store, PDFS / "lecture_05_sql_joins.pdf", "pdf")

    assert finished.state is JobState.SUCCEEDED
    assert finished.result["processing_status"] == ProcessingState.READY.value
    assert finished.result["total_source_units"] == 8
    assert finished.result["source_units"][5]["locator_value"] == 6


def test_partial_pdf_returns_partial_not_failed(store: InMemoryJobStore) -> None:
    finished = _run(store, PDFS / "partial_scan.pdf", "pdf")

    assert finished.state is JobState.PARTIAL
    assert finished.error is None
    assert finished.result["failed_locators"] == [2, 3]


def test_pptx_runs_through_the_queue(store: InMemoryJobStore) -> None:
    finished = _run(store, DECKS / "week_05_slides.pptx", "pptx")

    assert finished.state is JobState.SUCCEEDED
    assert finished.result["total_source_units"] == 6


def test_docx_runs_through_the_queue(store: InMemoryJobStore) -> None:
    finished = _run(store, DOCS / "lecture_notes.docx", "docx")

    assert finished.state is JobState.SUCCEEDED
    assert finished.result["total_source_units"] == 4


def test_job_result_carries_the_processed_document_identity(
    store: InMemoryJobStore,
) -> None:
    finished = _run(store, PDFS / "lecture_05_sql_joins.pdf", "pdf")

    assert finished.result["processed_document_uuid"]
    assert finished.result["file_hash"]
    assert finished.result["extractor_version"]


def test_password_protected_pdf_fails_without_retrying(
    store: InMemoryJobStore,
) -> None:
    finished = _run(store, PDFS / "encrypted.pdf", "pdf")

    assert finished.state is JobState.FAILED
    assert finished.error.code == "password_protected_pdf"
    assert finished.attempts == 1


def test_unsupported_material_type_is_rejected(store: InMemoryJobStore) -> None:
    finished = _run(store, PDFS / "lecture_05_sql_joins.pdf", "audio")

    assert finished.state is JobState.FAILED
    assert finished.error.code == "unsupported_material_type"


def test_missing_payload_fields_are_rejected(store: InMemoryJobStore) -> None:
    job = make_job(JobType.DOCUMENT_PROCESSING)
    store.enqueue(job)
    run_worker(store, max_jobs=1)

    finished = store.get(job.job_uuid)
    assert finished.state is JobState.FAILED
    assert finished.error.code == "invalid_payload"


def test_reprocessing_the_same_file_is_idempotent() -> None:
    """Retrying must not produce different content for the same input."""
    first, _ = process(PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF)
    second, _ = process(PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF)

    assert [u.content_hash for u in first] == [u.content_hash for u in second]


# --- all formats agree on the contract ------------------------------------------


def test_every_format_produces_traceable_source_units() -> None:
    cases = [
        (PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF),
        (DECKS / "week_05_slides.pptx", MaterialType.PPTX),
        (DOCS / "lecture_notes.docx", MaterialType.DOCX),
    ]

    for path, material_type in cases:
        units, document = process(path, material_type)

        assert units, f"{material_type.value} produced no source units"
        assert all(u.citation() for u in units)
        assert all(u.content_hash for u in units)
        assert all(0.0 <= u.extraction_confidence <= 1.0 for u in units)
        assert document.processing_status in {
            ProcessingState.READY,
            ProcessingState.PARTIAL,
        }


# --- declared role survives extraction ------------------------------------------


def test_the_declared_material_role_survives_extraction() -> None:
    """A syllabus uploaded as a PDF must stay a syllabus.

    Every extractor reports the format it just parsed, so a course outline came
    back labelled `pdf` and the role was lost. Scope evidence then became
    indistinguishable from teaching material, which collapses the distinction
    the course map is built on.
    """
    units, document = process_material(
        data=(PDFS / "arithmetic_heading.pdf").read_bytes(),
        material_type=MaterialType.COURSE_OUTLINE,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )

    assert document.material_type is MaterialType.COURSE_OUTLINE
    assert all(u.material_type is MaterialType.COURSE_OUTLINE for u in units)


def test_past_questions_keep_their_role_too() -> None:
    units, _ = process_material(
        data=(PDFS / "arithmetic_heading.pdf").read_bytes(),
        material_type=MaterialType.PAST_QUESTIONS,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )

    assert all(u.material_type is MaterialType.PAST_QUESTIONS for u in units)


def test_locators_still_follow_the_file_format_not_the_role() -> None:
    """Role and format are different things; only format decides addressing.

    A deck uploaded as a syllabus is still addressed by slide, because that is
    what a reader can actually turn to.
    """
    units, _ = process(DECKS / "week_05_slides.pptx", MaterialType.PPTX)
    outline_units, _ = process_material(
        data=(DECKS / "week_05_slides.pptx").read_bytes(),
        material_type=MaterialType.COURSE_OUTLINE,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )

    assert units[0].locator_type is LocatorType.SLIDE
    assert outline_units[0].locator_type is LocatorType.SLIDE
    assert outline_units[0].material_type is MaterialType.COURSE_OUTLINE


def test_a_syllabus_is_readable_in_any_format() -> None:
    """Lecturers publish outlines as Word files and decks, not only PDFs.

    Extractor choice used to follow the declared type, so every non-PDF
    syllabus was handed to the PDF extractor and died with `corrupt_pdf`. The
    outline is the scope anchor for the whole course map, so losing it loses
    the distinction between what a course covers and what it teaches.
    """
    cases = [
        PDFS / "arithmetic_heading.pdf",
        DOCS / "lecture_notes.docx",
        DECKS / "week_05_slides.pptx",
    ]

    for path in cases:
        units, document = process_material(
            data=path.read_bytes(),
            material_type=MaterialType.COURSE_OUTLINE,
            course_uuid=uuid4(),
            material_uuid=uuid4(),
        )

        assert units, f"{path.name} produced no units"
        assert document.material_type is MaterialType.COURSE_OUTLINE
        assert all(u.material_type is MaterialType.COURSE_OUTLINE for u in units)


def test_the_format_is_read_from_the_bytes() -> None:
    """The declared type carries the role; only the bytes carry the format."""
    from app.documents.pipeline import detect_format

    assert detect_format((PDFS / "arithmetic_heading.pdf").read_bytes()) is (
        MaterialType.PDF
    )
    assert detect_format((DOCS / "lecture_notes.docx").read_bytes()) is (
        MaterialType.DOCX
    )
    assert detect_format((DECKS / "week_05_slides.pptx").read_bytes()) is (
        MaterialType.PPTX
    )


def test_an_unrecognised_format_falls_back_to_what_was_declared() -> None:
    """Guessing wrongly is worse than deferring to the caller."""
    from app.documents.pipeline import detect_format

    assert detect_format(b"not a document of any kind") is None
