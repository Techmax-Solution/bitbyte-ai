"""Indexing and search against a real database.

These exist because unit tests over hand-built `SearchResult` objects cannot see
what the database actually stores. `material_type` was silently defaulting to
"pdf" for every chunk while a green unit test asserted outline behaviour on a
result it had constructed itself.

Skipped automatically when Postgres is unreachable, so the suite stays green
without Docker. Run `docker compose up -d postgres` to exercise them.
"""

from uuid import uuid4

import pytest
from sqlalchemy import text

from app.core.enums import MaterialType, ProcessingState
from app.documents.source_units import (
    ContentType,
    ExtractionMethod,
    LocatorType,
    ProcessedDocument,
    SourceUnit,
    content_hash,
    measure,
)
from app.retrieval.evidence import _is_scope_evidence
from app.retrieval.indexing import index_material, invalidate_material
from app.retrieval.search import SearchFilters, search


def _database_available() -> bool:
    try:
        from app.core.database import init_schema, session_scope

        init_schema()
        with session_scope() as session:
            session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _database_available(),
    reason="Postgres not running (docker compose up -d postgres)",
)


@pytest.fixture
def session():
    """A session whose chunks are removed afterwards, so tests cannot bleed."""
    from app.core.database import session_scope

    with session_scope() as active:
        yield active
        active.execute(text("DELETE FROM retrieval_chunks"))
        active.execute(text("DELETE FROM retrieval_indexes"))


def make_unit(
    course_uuid,
    material_uuid,
    body: str,
    locator: int = 1,
    heading: str | None = None,
    material_type: MaterialType = MaterialType.PDF,
    confidence: float = 0.98,
    method: ExtractionMethod = ExtractionMethod.NATIVE,
) -> SourceUnit:
    return SourceUnit(
        material_uuid=material_uuid,
        course_uuid=course_uuid,
        material_type=material_type,
        locator_type=LocatorType.PAGE,
        locator_value=locator,
        heading=heading,
        heading_path=heading,
        raw_text=body,
        normalized_text=body,
        content_type=ContentType.PARAGRAPH,
        sequence=locator - 1,
        extraction_method=method,
        extraction_confidence=confidence,
        statistics=measure(body),
        content_hash=content_hash(body),
    )


def make_document(
    course_uuid, material_uuid, material_type: MaterialType = MaterialType.PDF
) -> ProcessedDocument:
    return ProcessedDocument(
        material_uuid=material_uuid,
        course_uuid=course_uuid,
        material_type=material_type,
        file_hash=uuid4().hex,
        processing_status=ProcessingState.READY,
    )


ADDITION = (
    "Addition\n1 + 1 = 2\nAddition combines two quantities into a single total. "
    "When one is added to one the result is two, the simplest case of combining "
    "quantities in arithmetic."
)


# --- material type survives the round trip --------------------------------------


def test_material_type_is_stored_not_defaulted(session) -> None:
    """Regression: every chunk was written as "pdf" whatever it came from.

    `_persist_chunks` never set the column, so the default won. A syllabus
    became indistinguishable from a lecture, and scope evidence was lost.
    """
    course, material = uuid4(), uuid4()
    units = [
        make_unit(
            course,
            material,
            "Arithmetic Operations\n- Addition\n- Subtraction",
            heading="Course Outline",
            material_type=MaterialType.COURSE_OUTLINE,
        )
    ]
    index_material(
        session, units, make_document(course, material, MaterialType.COURSE_OUTLINE)
    )

    results = search(
        session, "arithmetic operations", SearchFilters(course_uuid=course)
    )

    assert results
    assert results[0].material_type == "course_outline"


def test_a_retrieved_outline_is_recognised_as_scope_evidence(session) -> None:
    """The consequence that matters: an outline must be usable as scope proof."""
    course, material = uuid4(), uuid4()
    units = [
        make_unit(
            course,
            material,
            "Arithmetic Operations\n- Addition\n- Multiplication",
            heading="Week Plan",
            material_type=MaterialType.COURSE_OUTLINE,
        )
    ]
    index_material(
        session, units, make_document(course, material, MaterialType.COURSE_OUTLINE)
    )

    results = search(
        session, "arithmetic operations", SearchFilters(course_uuid=course)
    )

    assert _is_scope_evidence(results[0])


def test_a_lecture_is_not_mistaken_for_scope_evidence(session) -> None:
    """The other half: teaching material must not masquerade as a syllabus."""
    course, material = uuid4(), uuid4()
    units = [make_unit(course, material, ADDITION, heading="Addition")]
    index_material(session, units, make_document(course, material))

    results = search(session, "addition", SearchFilters(course_uuid=course))

    assert results
    assert not _is_scope_evidence(results[0])


def test_material_types_can_be_filtered_on(session) -> None:
    """The filter silently matched nothing while every row said "pdf"."""
    course = uuid4()
    outline, lecture = uuid4(), uuid4()

    index_material(
        session,
        [
            make_unit(
                course,
                outline,
                "Arithmetic Operations\n- Addition",
                heading="Outline",
                material_type=MaterialType.COURSE_OUTLINE,
            )
        ],
        make_document(course, outline, MaterialType.COURSE_OUTLINE),
    )
    index_material(
        session,
        [make_unit(course, lecture, ADDITION, heading="Addition")],
        make_document(course, lecture),
    )

    outline_only = search(
        session,
        "addition",
        SearchFilters(course_uuid=course, material_types=["course_outline"]),
    )

    assert outline_only
    assert all(r.material_type == "course_outline" for r in outline_only)


# --- course isolation and lifecycle ---------------------------------------------


def test_retrieval_never_crosses_a_course_boundary(session) -> None:
    """Similar vectors in another course must be unreachable, not merely ranked low."""
    course_a, course_b = uuid4(), uuid4()
    material_a, material_b = uuid4(), uuid4()

    index_material(
        session,
        [
            make_unit(
                course_a,
                material_a,
                "Binary Trees\nA binary tree is a structure where each node has "
                "at most two children, called left and right.",
                heading="Binary Trees",
            )
        ],
        make_document(course_a, material_a),
    )
    index_material(
        session,
        [
            make_unit(
                course_b,
                material_b,
                "Binary Search\nBinary search repeatedly halves a sorted range "
                "until the target value is located.",
                heading="Binary Search",
            )
        ],
        make_document(course_b, material_b),
    )

    results = search(session, "binary", SearchFilters(course_uuid=course_a))

    assert results
    assert all(r.course_uuid == course_a for r in results)


def test_a_deleted_material_leaves_active_retrieval(session) -> None:
    course, material = uuid4(), uuid4()
    index_material(
        session,
        [make_unit(course, material, ADDITION, heading="Addition")],
        make_document(course, material),
    )

    invalidate_material(session, course, material)

    assert search(session, "addition", SearchFilters(course_uuid=course)) == []


def test_reindexing_the_same_material_does_not_duplicate_it(session) -> None:
    """A reprocessed document must not appear twice as agreeing evidence."""
    course, material = uuid4(), uuid4()
    units = [make_unit(course, material, ADDITION, heading="Addition")]
    document = make_document(course, material)

    first = index_material(session, units, document)
    second = index_material(session, units, document)

    active = session.execute(
        text("SELECT count(*) FROM retrieval_chunks WHERE status = 'active'")
    ).scalar()

    assert second.reused
    assert active == first.chunk_count
