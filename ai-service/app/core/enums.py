"""Shared enumerations.

These values are part of the Laravel<->AI contract and are surfaced to students
through the UI. Changing a value is a breaking contract change: coordinate with
the backend team and bump the API version.
"""

from enum import Enum


class ProcessingState(str, Enum):
    """Material processing states (PRD 07).

    Laravel renders these directly to the student, so the wording of each state's
    user-facing meaning is fixed by the PRD:

    QUEUED      file received, waiting for processing
    PROCESSING  content extraction/analysis underway
    READY       usable in map generation
    PARTIAL     some pages/slides unreadable or uncertain
    FAILED      cannot reliably process
    UNSUPPORTED type/size/policy not allowed
    """

    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    PARTIAL = "partial"
    FAILED = "failed"
    UNSUPPORTED = "unsupported"


class JobState(str, Enum):
    """Lifecycle of an AI job.

    Distinct from ProcessingState: a job is a unit of work, a material is a
    domain object. A single material may be touched by several jobs.
    """

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobType(str, Enum):
    """Work Laravel can ask the AI service to perform."""

    DOCUMENT_PROCESSING = "document_processing"
    RETRIEVAL_INDEXING = "retrieval_indexing"
    COURSE_MAP_GENERATION = "course_map_generation"
    STUDY_PLAN_GENERATION = "study_plan_generation"
    LESSON_GENERATION = "lesson_generation"
    FLASHCARD_GENERATION = "flashcard_generation"
    QUIZ_GENERATION = "quiz_generation"
    MOCK_GENERATION = "mock_generation"


class ProvenanceType(str, Enum):
    """Source labels (PRD 18).

    Every material AI claim carries one of these. INSUFFICIENT_EVIDENCE is a
    successful outcome, not an error: it means the source set cannot support a
    reliable answer and the system must say so rather than invent certainty.
    """

    LECTURER_SOURCE = "lecturer_source"
    STUDENT_SOURCE = "student_source"
    SUPPLEMENTARY = "supplementary"
    AI_INFERENCE = "ai_inference"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class MaterialType(str, Enum):
    """Supported material categories (PRD 07).

    Audio, video and handwriting are explicitly post-MVP and must be rejected as
    UNSUPPORTED rather than silently accepted.
    """

    COURSE_OUTLINE = "course_outline"
    PDF = "pdf"
    PPTX = "pptx"
    DOCX = "docx"
    IMAGE = "image"
    PAST_QUESTIONS = "past_questions"


class MasteryState(str, Enum):
    """Student-facing mastery ladder (PRD 14).

    NOT_ENOUGH_EVIDENCE is the correct state for a new topic. Never show 0%.
    """

    NOT_ENOUGH_EVIDENCE = "not_enough_evidence"
    EMERGING = "emerging"
    DEVELOPING = "developing"
    SECURE = "secure"
    STRONG = "strong"


class ConfidenceBand(str, Enum):
    """Coarse confidence exposed to students alongside any estimate."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
