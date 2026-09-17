"""Course map proposal contract.

What the AI service hands to Laravel. Every type here describes a *proposal*:
the service analyses materials and suggests a structure, the student reviews it,
and Laravel stores what they confirm. Nothing in this module is canonical.

Two distinctions are load-bearing and must never collapse into one another:

**Scope vs coverage.** Scope answers "is this topic part of the course?" and
usually comes from a syllabus. Coverage answers "is there enough uploaded
material to actually learn it?" and comes from the teaching materials. A
syllabus listing Multiplication proves scope and proves nothing about coverage.
Conflating them is how a study plan sends a student to learn a topic their
materials do not teach.

**Evidence vs inference.** Every item records whether a source states it or the
system inferred it. An inferred module boundary is a suggestion; a heading in a
lecturer's slides is evidence. The student is entitled to know which is which.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import ProvenanceType

# Bumped when proposal generation changes in a way that alters output. Stored on
# every proposal so regenerations are comparable and reruns are idempotent.
GENERATOR_VERSION = "1.0.0"


class ProposalStatus(str, Enum):
    """Where a proposal sits in the review lifecycle.

    A generated map is never READY on its own. It stays NEEDS_REVIEW until a
    student confirms it, because presenting an unreviewed AI interpretation as
    lecturer-approved structure is exactly the trust failure this phase exists
    to avoid.
    """

    DRAFT = "draft"
    NEEDS_REVIEW = "needs_review"
    CONFIRMED = "confirmed"
    SUPERSEDED = "superseded"
    STALE = "stale"


class ScopeStatus(str, Enum):
    """Whether a topic belongs to the course, and on whose authority."""

    CONFIRMED_SCOPE = "confirmed_scope"
    PROBABLE_SCOPE = "probable_scope"
    INFERRED_SCOPE = "inferred_scope"
    NOT_IN_SCOPE = "not_in_scope"
    UNKNOWN = "unknown"


class CoverageStatus(str, Enum):
    """How much usable teaching material supports a topic.

    MENTION_ONLY is the state that matters most. A slide reading "Week 3:
    Multiplication" contains the word without teaching anything, and treating
    that as coverage is the easiest route to a confident, well-cited, useless
    study plan.
    """

    STRONG = "strong"
    ADEQUATE = "adequate"
    LIMITED = "limited"
    MENTION_ONLY = "mention_only"
    MISSING = "missing"
    CONFLICTING = "conflicting"
    LOW_CONFIDENCE = "low_confidence"


class EvidenceType(str, Enum):
    """How firmly a source backs a claim."""

    EXPLICIT = "explicit"
    STRUCTURAL = "structural"
    INFERRED = "inferred"


class ReviewFlag(str, Enum):
    """Why an item is worth a student's attention.

    Flags are reasons, not severities. The UI decides what to surface; the
    service only records what it noticed.
    """

    LOW_CONFIDENCE = "low_confidence"
    MISSING_COVERAGE = "missing_coverage"
    MENTION_ONLY = "mention_only"
    CONFLICTING_SOURCES = "conflicting_sources"
    AI_INFERRED = "ai_inferred"
    POSSIBLE_DUPLICATE = "possible_duplicate"
    UNCERTAIN_MODULE = "uncertain_module"
    DEPENDENCY_UNCERTAIN = "dependency_uncertain"
    SPARSE_EVIDENCE = "sparse_evidence"
    OUT_OF_SYLLABUS = "out_of_syllabus"
    UNREADABLE_SOURCE_DEPENDENCY = "unreadable_source_dependency"
    DEPENDENCY_CYCLE = "dependency_cycle"


class ChangeType(str, Enum):
    """A difference between a confirmed map and a new proposal."""

    TOPIC_ADDED = "topic_added"
    TOPIC_REMOVAL_SUGGESTED = "topic_removal_suggested"
    TOPIC_RENAME_SUGGESTED = "topic_rename_suggested"
    COVERAGE_IMPROVED = "coverage_improved"
    COVERAGE_REDUCED = "coverage_reduced"
    SOURCE_ADDED = "source_added"
    SOURCE_REMOVED = "source_removed"
    CONFLICT_DETECTED = "conflict_detected"
    CONFLICT_RESOLVED = "conflict_resolved"
    DEPENDENCY_ADDED = "dependency_added"
    DEPENDENCY_REMOVED = "dependency_removed"
    MODULE_CHANGE = "module_change"
    POSSIBLE_DUPLICATE = "possible_duplicate"
    RECONSIDER_EXCLUSION = "reconsider_exclusion"


class SourceReference(BaseModel):
    """A pointer to the evidence behind a proposed item.

    Carries the source unit identifiers so a reader can be taken back to the
    exact extracted text rather than merely the file.
    """

    model_config = ConfigDict(frozen=True)

    material_uuid: UUID
    source_unit_uuids: list[UUID] = Field(default_factory=list)
    locator: str
    heading_path: str | None = None
    material_type: str = "pdf"
    reliability: str = "high"
    excerpt: str = ""


class LearningObjective(BaseModel):
    """Something a student should be able to do after studying a topic.

    `is_ai_inferred` separates a lecturer's stated outcome from a summary the
    system derived. Presenting the latter in the lecturer's voice would
    misrepresent the course.
    """

    text: str
    is_ai_inferred: bool = False
    source_refs: list[SourceReference] = Field(default_factory=list)


class ImportantConcept(BaseModel):
    """A named concept inside a topic, with the evidence that introduced it."""

    name: str
    is_ai_inferred: bool = False
    source_refs: list[SourceReference] = Field(default_factory=list)


class CoverageAssessment(BaseModel):
    """What the uploaded material can actually teach about one topic."""

    status: CoverageStatus
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    supporting_refs: list[SourceReference] = Field(default_factory=list)
    conflicting_refs: list[SourceReference] = Field(default_factory=list)
    covered_aspects: list[str] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)
    explanation: str = ""

    @property
    def is_teachable(self) -> bool:
        """Whether a lesson could honestly be built from this evidence."""
        return self.status in {
            CoverageStatus.STRONG,
            CoverageStatus.ADEQUATE,
            CoverageStatus.LIMITED,
        }


class ProposedTopic(BaseModel):
    """A topic the AI proposes, with everything a student needs to judge it."""

    uuid: UUID = Field(default_factory=uuid4)
    module_uuid: UUID | None = None
    parent_topic_uuid: UUID | None = None

    title: str
    # Stable identity that survives renaming. Laravel must round-trip this on
    # confirmed topics, otherwise a student's rename can only be protected by
    # the weaker source-overlap match.
    origin_key: str
    sequence: int = 0

    scope_status: ScopeStatus = ScopeStatus.UNKNOWN
    coverage: CoverageAssessment
    is_ai_inferred: bool = False
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)

    source_refs: list[SourceReference] = Field(default_factory=list)
    # Stable pointers to the places this topic was found, of the form
    # material:locator_type:locator. Unlike source unit UUIDs these survive
    # reprocessing, because they name a place in a document rather than an
    # object created by one extraction run.
    evidence_fingerprints: list[str] = Field(default_factory=list)
    learning_objectives: list[LearningObjective] = Field(default_factory=list)
    important_concepts: list[ImportantConcept] = Field(default_factory=list)
    past_question_refs: list[SourceReference] = Field(default_factory=list)

    duplicate_candidate_uuid: UUID | None = None
    duplicate_confidence: float = 0.0
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @property
    def provenance(self) -> ProvenanceType:
        """How this topic should be labelled to the student."""
        if self.is_ai_inferred:
            return ProvenanceType.AI_INFERENCE
        return ProvenanceType.LECTURER_SOURCE


class ProposedModule(BaseModel):
    """A grouping of topics.

    Modules taken from explicit MODULE/UNIT/WEEK labels carry evidence. Modules
    the system grouped itself are marked inferred, because pretending the
    lecturer drew those boundaries would be a fabrication.
    """

    uuid: UUID = Field(default_factory=uuid4)
    title: str
    sequence: int = 0
    is_ai_inferred: bool = False
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    source_refs: list[SourceReference] = Field(default_factory=list)
    review_flags: list[ReviewFlag] = Field(default_factory=list)


class ProposedDependency(BaseModel):
    """A proposed prerequisite relationship between two topics."""

    uuid: UUID = Field(default_factory=uuid4)
    prerequisite_topic_uuid: UUID
    dependent_topic_uuid: UUID
    evidence_type: EvidenceType
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    source_refs: list[SourceReference] = Field(default_factory=list)
    explanation: str = ""

    @property
    def is_ai_inferred(self) -> bool:
        return self.evidence_type is EvidenceType.INFERRED


class CoverageGap(BaseModel):
    """A topic the course claims to cover but the materials do not teach.

    The honest product response is to ask for more material, never to fill the
    gap from general knowledge.
    """

    topic_uuid: UUID
    topic_title: str
    scope_status: ScopeStatus
    coverage_status: CoverageStatus
    reason: str


class MapChange(BaseModel):
    """One difference between the confirmed map and a new proposal."""

    change_type: ChangeType
    topic_uuid: UUID | None = None
    topic_title: str = ""
    before: str | None = None
    after: str | None = None
    reason: str = ""
    source_refs: list[SourceReference] = Field(default_factory=list)


class CourseMapProposal(BaseModel):
    """A complete, reviewable proposal for one course.

    `source_snapshot_hash` records exactly which material versions produced it,
    so a stale proposal is recognisable and a rerun over unchanged inputs is a
    no-op rather than a second competing proposal.
    """

    uuid: UUID = Field(default_factory=uuid4)
    course_uuid: UUID
    proposal_version: int = 1
    status: ProposalStatus = ProposalStatus.NEEDS_REVIEW

    source_snapshot_hash: str = ""
    generator_version: str = GENERATOR_VERSION
    embedding_model: str = ""
    generated_at: datetime | None = None

    modules: list[ProposedModule] = Field(default_factory=list)
    topics: list[ProposedTopic] = Field(default_factory=list)
    dependencies: list[ProposedDependency] = Field(default_factory=list)
    coverage_gaps: list[CoverageGap] = Field(default_factory=list)
    changes: list[MapChange] = Field(default_factory=list)

    overall_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    has_scope_anchor: bool = False
    warnings: list[str] = Field(default_factory=list)

    @property
    def topic_count(self) -> int:
        return len(self.topics)

    @property
    def ai_inferred_count(self) -> int:
        return sum(1 for topic in self.topics if topic.is_ai_inferred)

    @property
    def teachable_topic_count(self) -> int:
        """Topics a lesson could honestly be built from today."""
        return sum(1 for topic in self.topics if topic.coverage.is_teachable)

    def topic_by_origin_key(self, origin_key: str) -> ProposedTopic | None:
        return next((t for t in self.topics if t.origin_key == origin_key), None)


class ConfirmedTopic(BaseModel):
    """A topic as the student confirmed it, sent back by Laravel.

    This is *input* to the service, not something it owns. The student's title,
    ordering and exclusion decisions are authoritative and the proposal layer
    must never silently undo them.
    """

    uuid: UUID
    title: str
    origin_key: str = ""
    module_title: str | None = None
    sequence: int = 0
    excluded: bool = False
    source_unit_uuids: list[UUID] = Field(default_factory=list)
    evidence_fingerprints: list[str] = Field(default_factory=list)
    coverage_status: CoverageStatus | None = None
    student_edited: bool = False


class ConfirmedMap(BaseModel):
    """The canonical map Laravel owns, supplied so proposals can be diffed."""

    course_uuid: UUID
    map_version: int = 1
    topics: list[ConfirmedTopic] = Field(default_factory=list)

    def by_origin_key(self, origin_key: str) -> ConfirmedTopic | None:
        return next((t for t in self.topics if t.origin_key == origin_key), None)

    @property
    def excluded_origin_keys(self) -> set[str]:
        return {t.origin_key for t in self.topics if t.excluded and t.origin_key}
