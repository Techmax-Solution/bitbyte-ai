"""Tests for the provenance primitives every citation depends on."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.enums import MaterialType, ProvenanceType
from app.core.schemas import Chunk, Evidence, SourceRef
from app.core.enums import ConfidenceBand


def _source(material_type: MaterialType = MaterialType.PDF, page: int = 6) -> SourceRef:
    return SourceRef(
        material_uuid=uuid4(),
        material_type=material_type,
        page_or_slide=page,
        provenance_type=ProvenanceType.LECTURER_SOURCE,
    )


def _chunk(confidence: float) -> Chunk:
    return Chunk(
        chunk_uuid=uuid4(),
        course_uuid=uuid4(),
        source=_source(),
        text="A join combines rows from two relations.",
        content_hash="abc123",
        extraction_confidence=confidence,
    )


def test_pptx_citation_says_slide_not_page() -> None:
    assert "slide 6" in _source(MaterialType.PPTX).label()
    assert "page 6" in _source(MaterialType.PDF).label()


def test_page_numbers_are_one_indexed() -> None:
    with pytest.raises(ValidationError):
        SourceRef(
            material_uuid=uuid4(),
            material_type=MaterialType.PDF,
            page_or_slide=0,
            provenance_type=ProvenanceType.LECTURER_SOURCE,
        )


def test_confidence_must_be_a_probability() -> None:
    with pytest.raises(ValidationError):
        _chunk(1.4)


def test_low_confidence_chunk_is_not_assessment_safe() -> None:
    assert _chunk(0.92).is_assessment_safe()
    assert not _chunk(0.40).is_assessment_safe()


def test_insufficient_evidence_is_never_sufficient() -> None:
    evidence = Evidence(
        chunks=[_chunk(0.9)],
        provenance_type=ProvenanceType.INSUFFICIENT_EVIDENCE,
        confidence=ConfidenceBand.LOW,
    )
    assert not evidence.is_sufficient


def test_evidence_with_no_chunks_is_not_sufficient() -> None:
    evidence = Evidence(
        chunks=[],
        provenance_type=ProvenanceType.LECTURER_SOURCE,
        confidence=ConfidenceBand.HIGH,
    )
    assert not evidence.is_sufficient
