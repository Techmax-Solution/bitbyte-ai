"""Core contract models shared across AI domains."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import (
    ConfidenceBand,
    JobState,
    JobType,
    MaterialType,
    ProvenanceType,
)


class SourceRef(BaseModel):
    """A resolvable pointer into an uploaded material."""

    model_config = ConfigDict(frozen=True)

    material_uuid: UUID
    material_type: MaterialType
    page_or_slide: int | None = Field(default=None, ge=1)
    section: str | None = None
    provenance_type: ProvenanceType

    def label(self) -> str:
        """Short human-readable citation, e.g. 'Lecture 5.pdf - page 6'."""
        if self.page_or_slide is None:
            return str(self.material_uuid)
        unit = "slide" if self.material_type is MaterialType.PPTX else "page"
        return f"{self.material_uuid} - {unit} {self.page_or_slide}"


class Chunk(BaseModel):
    """A retrievable unit of extracted course material."""

    chunk_uuid: UUID
    # Absent for student-level work: planning spans every course.
    course_uuid: UUID | None = None
    source: SourceRef
    text: str
    content_hash: str
    extraction_confidence: float = Field(ge=0.0, le=1.0)
    token_count: int | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def is_assessment_safe(self, threshold: float = 0.75) -> bool:
        """Whether this chunk is reliable enough to back scored assessment."""
        return self.extraction_confidence >= threshold


class Evidence(BaseModel):
    """Retrieved support for a generated claim."""

    chunks: list[Chunk] = Field(default_factory=list)
    provenance_type: ProvenanceType
    confidence: ConfidenceBand

    @property
    def is_sufficient(self) -> bool:
        return (
            self.provenance_type is not ProvenanceType.INSUFFICIENT_EVIDENCE
            and bool(self.chunks)
        )


class JobRequest(BaseModel):
    """Work submitted by Laravel."""

    job_type: JobType
    # Absent for student-level work. Study planning spans every course a
    # student is taking, so there is no one course to name.
    course_uuid: UUID | None = None
    correlation_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    callback_url: str | None = None


class JobError(BaseModel):
    """User-safe failure description."""

    code: str
    detail: str | None = None
    retryable: bool = False


class JobStatus(BaseModel):
    """Current state of a submitted job."""

    job_uuid: UUID
    job_type: JobType
    state: JobState
    # Absent for student-level work. Study planning spans every course a
    # student is taking, so there is no one course to name.
    course_uuid: UUID | None = None
    correlation_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    attempts: int = 0
    result: dict[str, Any] | None = None
    error: JobError | None = None

    @property
    def is_terminal(self) -> bool:
        return self.state in {
            JobState.SUCCEEDED,
            JobState.PARTIAL,
            JobState.FAILED,
            JobState.CANCELLED,
        }
