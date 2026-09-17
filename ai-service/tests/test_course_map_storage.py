"""Course map generation against a real database.

The unit tests upstream build source units by hand, which is exactly the blind
spot that let `material_type` default to "pdf" for every chunk in Phase 2 while
a green test asserted outline behaviour on an object it had constructed itself.

So these run the real path: index materials through Phase 2, then generate a map
from nothing but what the database holds. If chunk persistence loses a column
the map depends on, it fails here rather than in production.

Skipped automatically when Postgres is unreachable. Run
`docker compose up -d postgres` to exercise them.
"""

from uuid import uuid4

import pytest
from sqlalchemy import text

from app.core.enums import MaterialType, ProcessingState, ProvenanceType
from app.course_intelligence.proposal import (
    generate_proposal,
    load_course_units,
    snapshot_hash,
)
from app.course_intelligence.schemas import (
    ConfirmedMap,
    ConfirmedTopic,
    CoverageStatus,
    ScopeStatus,
)
from app.course_intelligence.storage import current_proposal, save_proposal
from app.course_intelligence.vocabulary import merge_key
from app.documents.source_units import (
    ContentType,
    ExtractionMethod,
    LocatorType,
    ProcessedDocument,
    SourceUnit,
    content_hash,
    measure,
)
from app.evaluation.course_map import measure_proposal
from app.retrieval.indexing import index_material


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
    from app.core.database import session_scope

    with session_scope() as active:
        yield active
        active.execute(text("DELETE FROM proposed_dependencies"))
        active.execute(text("DELETE FROM proposed_topics"))
        active.execute(text("DELETE FROM proposed_modules"))
        active.execute(text("DELETE FROM course_map_proposals"))
        active.execute(text("DELETE FROM retrieval_chunks"))
        active.execute(text("DELETE FROM retrieval_indexes"))


def make_unit(
    course_uuid,
    material_uuid,
    body: str,
    locator: int = 1,
    heading: str | None = None,
    material_type: MaterialType = MaterialType.PDF,
    sequence: int = 0,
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
        sequence=sequence,
        extraction_method=ExtractionMethod.NATIVE,
        extraction_confidence=0.98,
        statistics=measure(body),
        content_hash=content_hash(body),
    )


def document(course_uuid, material_uuid, units, material_type) -> ProcessedDocument:
    return ProcessedDocument(
        material_uuid=material_uuid,
        course_uuid=course_uuid,
        material_type=material_type,
        processing_status=ProcessingState.READY,
        file_hash=content_hash(f"{material_uuid}"),
        extractor_version="1.0.0",
    )


def index(session, course_uuid, material_uuid, units, material_type, provenance=None):
    return index_material(
        session,
        units,
        document(course_uuid, material_uuid, units, material_type),
        provenance_type=provenance or ProvenanceType.LECTURER_SOURCE,
    )


def arithmetic_course(session, course_uuid):
    """A syllabus listing four operations, and a lecture teaching only one."""
    syllabus = uuid4()
    lecture = uuid4()

    index(
        session,
        course_uuid,
        syllabus,
        [
            make_unit(
                course_uuid,
                syllabus,
                "- Addition\n- Subtraction\n- Multiplication\n- Division",
                heading="Course Outline",
                material_type=MaterialType.COURSE_OUTLINE,
            )
        ],
        MaterialType.COURSE_OUTLINE,
    )
    index(
        session,
        course_uuid,
        lecture,
        [
            make_unit(
                course_uuid,
                lecture,
                "Addition is combining two numbers. For example 1 + 1 = 2.",
                heading="Addition",
            )
        ],
        MaterialType.PDF,
    )
    return syllabus, lecture


# --- the round trip through the database ------------------------------------------


def test_source_units_survive_the_trip_through_chunk_storage(session) -> None:
    """The regression that motivates this file.

    A map is built from chunks, so anything chunk persistence drops is a column
    the map silently loses. A syllabus that comes back as a PDF cannot anchor
    scope.
    """
    course = uuid4()
    arithmetic_course(session, course)

    units, student_materials = load_course_units(session, course)

    assert any(u.material_type is MaterialType.COURSE_OUTLINE for u in units)
    assert any(u.material_type is MaterialType.PDF for u in units)
    assert all(u.heading for u in units)
    assert student_materials == set()


def test_a_students_own_upload_is_recognised_from_its_provenance(session) -> None:
    """Read from what Laravel already sets at indexing time, not asked for again."""
    course = uuid4()
    notes = uuid4()
    index(
        session,
        course,
        notes,
        [make_unit(course, notes, "My own notes.", heading="Modular Arithmetic")],
        MaterialType.PDF,
        provenance=ProvenanceType.STUDENT_SOURCE,
    )

    _, student_materials = load_course_units(session, course)

    assert student_materials == {notes}


# --- the acceptance scenario, end to end --------------------------------------------


def test_a_syllabus_scopes_four_topics_and_the_material_teaches_one(session) -> None:
    """The phase in one test.

    Scope comes from the syllabus, coverage from the teaching material, and the
    gap between them is the thing a study plan must not paper over.
    """
    course = uuid4()
    arithmetic_course(session, course)

    proposal = generate_proposal(session, course)

    by_title = {t.title: t for t in proposal.topics}
    assert {"Addition", "Subtraction", "Multiplication", "Division"} <= set(by_title)
    assert all(
        by_title[name].scope_status is ScopeStatus.CONFIRMED_SCOPE
        for name in ("Addition", "Subtraction", "Multiplication", "Division")
    )

    assert by_title["Addition"].coverage.is_teachable
    assert by_title["Subtraction"].coverage.status is CoverageStatus.MISSING

    gaps = {g.topic_title for g in proposal.coverage_gaps}
    assert {"Subtraction", "Multiplication", "Division"} <= gaps
    assert proposal.has_scope_anchor


def test_no_topic_is_proposed_that_the_documents_do_not_name(session) -> None:
    course = uuid4()
    arithmetic_course(session, course)

    metrics = measure_proposal(generate_proposal(session, course))

    assert metrics.unsupported_topic_rate == 0.0
    assert metrics.ai_inferred_rate == 0.0


def test_a_course_with_nothing_indexed_returns_an_empty_proposal(session) -> None:
    """Not an error. A course before its first upload is an ordinary state."""
    proposal = generate_proposal(session, uuid4())

    assert proposal.topics == []
    assert any("no_usable_sources" in w for w in proposal.warnings)


# --- idempotency --------------------------------------------------------------------


def test_the_same_materials_produce_the_same_snapshot(session) -> None:
    course = uuid4()
    arithmetic_course(session, course)

    assert snapshot_hash(session, course) == snapshot_hash(session, course)


def test_new_material_changes_the_snapshot(session) -> None:
    course = uuid4()
    arithmetic_course(session, course)
    before = snapshot_hash(session, course)

    extra = uuid4()
    index(
        session,
        course,
        extra,
        [make_unit(course, extra, "Taking away.", heading="Subtraction")],
        MaterialType.PDF,
    )

    assert snapshot_hash(session, course) != before


# --- persistence ---------------------------------------------------------------------


def test_a_saved_proposal_is_the_one_that_comes_back(session) -> None:
    course = uuid4()
    arithmetic_course(session, course)
    proposal = generate_proposal(session, course)

    save_proposal(session, proposal)
    stored = current_proposal(session, course)

    assert stored is not None
    assert stored.uuid == proposal.uuid
    assert stored.topic_count == proposal.topic_count
    assert len(stored.topics) == len(proposal.topics)


def test_regenerating_retires_the_previous_proposal(session) -> None:
    """Two current maps for one course makes "which am I looking at" unanswerable."""
    course = uuid4()
    arithmetic_course(session, course)

    save_proposal(session, generate_proposal(session, course))
    second = generate_proposal(session, course)
    save_proposal(session, second)

    stored = current_proposal(session, course)
    assert stored.uuid == second.uuid
    assert stored.proposal_version == 2


def test_a_topic_keeps_the_origin_key_a_rename_depends_on(session) -> None:
    course = uuid4()
    arithmetic_course(session, course)

    save_proposal(session, generate_proposal(session, course))
    stored = current_proposal(session, course)

    assert all(row.origin_key for row in stored.topics)
    assert all(row.evidence_fingerprints for row in stored.topics)


def test_an_exclusion_holds_through_a_real_regeneration(session) -> None:
    """The mandatory exclusion case, against the database."""
    course = uuid4()
    arithmetic_course(session, course)

    confirmed = ConfirmedMap(
        course_uuid=course,
        topics=[
            ConfirmedTopic(
                uuid=uuid4(),
                title="Addition",
                origin_key=merge_key("Addition"),
                excluded=True,
            )
        ],
    )

    proposal = generate_proposal(session, course, confirmed)

    assert "Addition" not in {t.title for t in proposal.topics}
