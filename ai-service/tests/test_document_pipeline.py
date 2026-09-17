"""Pipeline tests: a real file through the real job queue into citable chunks."""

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
from app.documents.pipeline import content_hash, process_material, summarise
from app.jobs import handlers  # noqa: F401 - registers the handler
from app.jobs.store import InMemoryJobStore
from app.jobs.worker import run_worker
from tests.test_job_queue import make_job

PDFS = Path(__file__).parent / "fixtures" / "pdfs"


@pytest.fixture(scope="module", autouse=True)
def ensure_fixtures() -> None:
    if not (PDFS / "lecture_05_sql_joins.pdf").exists():
        from tests.fixtures.make_pdfs import main

        main()


@pytest.fixture
def store() -> InMemoryJobStore:
    return InMemoryJobStore()


# --- chunk provenance ----------------------------------------------------------


def test_chunks_carry_a_resolvable_citation() -> None:
    course, material = uuid4(), uuid4()

    chunks, _ = process_material(
        data=(PDFS / "lecture_05_sql_joins.pdf").read_bytes(),
        material_type=MaterialType.PDF,
        course_uuid=course,
        material_uuid=material,
        provenance_type=ProvenanceType.LECTURER_SOURCE,
    )

    page_six = next(c for c in chunks if c.source.page_or_slide == 6)
    assert page_six.source.material_uuid == material
    assert page_six.course_uuid == course
    assert page_six.source.provenance_type is ProvenanceType.LECTURER_SOURCE
    assert "inner join" in page_six.text.lower()
    assert "page 6" in page_six.source.label()


def test_no_chunk_spans_a_page_boundary() -> None:
    """One page per chunk, so every citation names exactly one page."""
    chunks, result = process_material(
        data=(PDFS / "lecture_05_sql_joins.pdf").read_bytes(),
        material_type=MaterialType.PDF,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )

    pages = [c.source.page_or_slide for c in chunks]
    assert pages == sorted(pages)
    assert len(pages) == len(set(pages))
    assert len(chunks) == len(result.units)


def test_provenance_comes_from_laravel_not_inferred() -> None:
    """The file cannot say whose material it is; the caller must."""
    chunks, _ = process_material(
        data=(PDFS / "lecture_05_sql_joins.pdf").read_bytes(),
        material_type=MaterialType.PDF,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
        provenance_type=ProvenanceType.STUDENT_SOURCE,
    )

    assert all(
        c.source.provenance_type is ProvenanceType.STUDENT_SOURCE for c in chunks
    )


def test_identical_text_hashes_identically() -> None:
    assert content_hash("An inner join") == content_hash("An inner join")
    assert content_hash("An inner join") != content_hash("A left join")


# --- honest reporting ----------------------------------------------------------


def test_summary_names_the_unreadable_pages() -> None:
    """The student must be told which pages are missing, not just that some are."""
    chunks, result = process_material(
        data=(PDFS / "partial_scan.pdf").read_bytes(),
        material_type=MaterialType.PDF,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )

    summary = summarise(result, chunks)
    assert summary["processing_state"] == "partial"
    assert summary["unreadable_pages"] == [2, 3]
    assert summary["total_pages"] == 4
    assert summary["readable_pages"] == 2


def test_low_confidence_chunks_are_counted_separately() -> None:
    """Assessment-safe count must not silently equal the chunk count."""
    chunks, result = process_material(
        data=(PDFS / "lecture_05_sql_joins.pdf").read_bytes(),
        material_type=MaterialType.PDF,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )

    summary = summarise(result, chunks)
    assert summary["assessment_safe_chunks"] <= summary["chunk_count"]
    assert all(0.0 <= c.extraction_confidence <= 1.0 for c in chunks)


# --- through the job queue -----------------------------------------------------


def _document_job(store: InMemoryJobStore, filename: str, **extra):
    job = make_job(
        JobType.DOCUMENT_PROCESSING,
        material_uuid=str(uuid4()),
        material_type="pdf",
        file_path=str(PDFS / filename),
        **extra,
    )
    store.enqueue(job)
    run_worker(store, max_jobs=1)
    return store.get(job.job_uuid)


def test_clean_pdf_succeeds_through_the_queue(store: InMemoryJobStore) -> None:
    finished = _document_job(store, "lecture_05_sql_joins.pdf")

    assert finished.state is JobState.SUCCEEDED
    assert finished.result["processing_state"] == ProcessingState.READY.value
    assert finished.result["chunk_count"] == 8
    assert finished.result["chunks"][5]["source"]["page_or_slide"] == 6


def test_partial_pdf_returns_partial_not_failed(store: InMemoryJobStore) -> None:
    finished = _document_job(store, "partial_scan.pdf")

    assert finished.state is JobState.PARTIAL
    assert finished.error is None
    assert finished.result["unreadable_pages"] == [2, 3]


def test_password_protected_pdf_fails_without_retrying(
    store: InMemoryJobStore,
) -> None:
    """A permanent file problem must not burn three attempts."""
    finished = _document_job(store, "encrypted.pdf")

    assert finished.state is JobState.FAILED
    assert finished.error.code == "password_protected_pdf"
    assert finished.error.retryable is False
    assert finished.attempts == 1


def test_image_only_pdf_fails_with_no_readable_text(store: InMemoryJobStore) -> None:
    finished = _document_job(store, "image_only.pdf")

    assert finished.state is JobState.FAILED
    assert finished.error.code == "no_readable_text"


def test_missing_file_is_retryable(store: InMemoryJobStore) -> None:
    """A missing file may be a transient storage problem, unlike a bad file."""
    job = make_job(
        JobType.DOCUMENT_PROCESSING,
        material_uuid=str(uuid4()),
        material_type="pdf",
        file_path=str(PDFS / "does_not_exist.pdf"),
    )
    store.enqueue(job)
    run_worker(store, max_jobs=5)

    finished = store.get(job.job_uuid)
    assert finished.state is JobState.FAILED
    assert finished.error.code == "material_not_found"
    assert finished.attempts == 3


def test_unknown_material_type_is_rejected(store: InMemoryJobStore) -> None:
    job = make_job(
        JobType.DOCUMENT_PROCESSING,
        material_uuid=str(uuid4()),
        material_type="audio",
        file_path=str(PDFS / "lecture_05_sql_joins.pdf"),
    )
    store.enqueue(job)
    run_worker(store, max_jobs=1)

    finished = store.get(job.job_uuid)
    assert finished.state is JobState.FAILED
    assert finished.error.code == "unsupported_material_type"


def test_missing_payload_fields_are_rejected(store: InMemoryJobStore) -> None:
    job = make_job(JobType.DOCUMENT_PROCESSING)
    store.enqueue(job)
    run_worker(store, max_jobs=1)

    finished = store.get(job.job_uuid)
    assert finished.state is JobState.FAILED
    assert finished.error.code == "invalid_payload"


# --- pptx through the pipeline -------------------------------------------------

DECKS = Path(__file__).parent / "fixtures" / "pptx"


@pytest.fixture(scope="module", autouse=True)
def ensure_deck_fixtures() -> None:
    if not (DECKS / "week_05_slides.pptx").exists():
        from tests.fixtures.make_pptx import main

        main()


def test_pptx_chunks_cite_slides(store: InMemoryJobStore) -> None:
    """A deck chunk must cite a slide, and say "slide" when labelled."""
    chunks, _ = process_material(
        data=(DECKS / "week_05_slides.pptx").read_bytes(),
        material_type=MaterialType.PPTX,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )

    slide_four = next(c for c in chunks if c.source.page_or_slide == 4)
    assert slide_four.source.material_type is MaterialType.PPTX
    assert "slide 4" in slide_four.source.label()
    assert "inner join" in slide_four.text.lower()


def test_pptx_runs_through_the_job_queue(store: InMemoryJobStore) -> None:
    job = make_job(
        JobType.DOCUMENT_PROCESSING,
        material_uuid=str(uuid4()),
        material_type="pptx",
        file_path=str(DECKS / "week_05_slides.pptx"),
    )
    store.enqueue(job)
    run_worker(store, max_jobs=1)

    finished = store.get(job.job_uuid)
    assert finished.state is JobState.SUCCEEDED
    assert finished.result["chunk_count"] == 6
    assert finished.result["chunks"][3]["source"]["page_or_slide"] == 4


def test_partial_deck_returns_partial_through_the_queue(
    store: InMemoryJobStore,
) -> None:
    job = make_job(
        JobType.DOCUMENT_PROCESSING,
        material_uuid=str(uuid4()),
        material_type="pptx",
        file_path=str(DECKS / "partial_deck.pptx"),
    )
    store.enqueue(job)
    run_worker(store, max_jobs=1)

    finished = store.get(job.job_uuid)
    assert finished.state is JobState.PARTIAL
    assert finished.result["unreadable_pages"] == [2, 3]


def test_corrupt_deck_fails_without_retrying(store: InMemoryJobStore) -> None:
    job = make_job(
        JobType.DOCUMENT_PROCESSING,
        material_uuid=str(uuid4()),
        material_type="pptx",
        file_path=str(DECKS / "corrupt.pptx"),
    )
    store.enqueue(job)
    run_worker(store, max_jobs=5)

    finished = store.get(job.job_uuid)
    assert finished.state is JobState.FAILED
    assert finished.error.code in {"corrupt_pptx", "unreadable_pptx"}
    assert finished.attempts == 1


# --- docx through the pipeline -------------------------------------------------

DOCS = Path(__file__).parent / "fixtures" / "docx"


@pytest.fixture(scope="module", autouse=True)
def ensure_docx_fixtures() -> None:
    if not (DOCS / "lecture_notes.docx").exists():
        from tests.fixtures.make_docx import main

        main()


def test_docx_chunks_cite_their_heading_path() -> None:
    """A Word citation resolves by heading, since the file has no pages."""
    chunks, _ = process_material(
        data=(DOCS / "lecture_notes.docx").read_bytes(),
        material_type=MaterialType.DOCX,
        course_uuid=uuid4(),
        material_uuid=uuid4(),
    )

    inner = next(c for c in chunks if c.source.section.endswith("Inner Joins"))
    assert inner.source.material_type is MaterialType.DOCX
    assert "excluded entirely" in inner.text
    assert inner.source.page_or_slide >= 1


def test_docx_runs_through_the_job_queue(store: InMemoryJobStore) -> None:
    job = make_job(
        JobType.DOCUMENT_PROCESSING,
        material_uuid=str(uuid4()),
        material_type="docx",
        file_path=str(DOCS / "lecture_notes.docx"),
    )
    store.enqueue(job)
    run_worker(store, max_jobs=1)

    finished = store.get(job.job_uuid)
    assert finished.state is JobState.SUCCEEDED
    assert finished.result["chunk_count"] == 4


def test_docx_empty_section_returns_partial(store: InMemoryJobStore) -> None:
    job = make_job(
        JobType.DOCUMENT_PROCESSING,
        material_uuid=str(uuid4()),
        material_type="docx",
        file_path=str(DOCS / "empty_section.docx"),
    )
    store.enqueue(job)
    run_worker(store, max_jobs=1)

    finished = store.get(job.job_uuid)
    assert finished.state is JobState.PARTIAL
    assert finished.result["unreadable_pages"] == [2]


def test_corrupt_docx_fails_without_retrying(store: InMemoryJobStore) -> None:
    job = make_job(
        JobType.DOCUMENT_PROCESSING,
        material_uuid=str(uuid4()),
        material_type="docx",
        file_path=str(DOCS / "corrupt.docx"),
    )
    store.enqueue(job)
    run_worker(store, max_jobs=5)

    finished = store.get(job.job_uuid)
    assert finished.state is JobState.FAILED
    assert finished.error.code in {"corrupt_docx", "unreadable_docx"}
    assert finished.attempts == 1


# --- all three formats agree on the contract -----------------------------------


def test_every_format_produces_citable_chunks() -> None:
    """The point of the shared contract: one downstream code path for all three."""
    cases = [
        (PDFS / "lecture_05_sql_joins.pdf", MaterialType.PDF),
        (DECKS / "week_05_slides.pptx", MaterialType.PPTX),
        (DOCS / "lecture_notes.docx", MaterialType.DOCX),
    ]

    for path, material_type in cases:
        chunks, result = process_material(
            data=path.read_bytes(),
            material_type=material_type,
            course_uuid=uuid4(),
            material_uuid=uuid4(),
        )

        assert chunks, f"{material_type.value} produced no chunks"
        assert all(c.source.page_or_slide >= 1 for c in chunks)
        assert all(c.content_hash for c in chunks)
        assert all(0.0 <= c.extraction_confidence <= 1.0 for c in chunks)
        assert all(c.source.label() for c in chunks)
        assert result.state.value in {"ready", "partial"}
