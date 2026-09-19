"""Shared enumerations."""

from enum import Enum


class ProcessingState(str, Enum):
    """Material processing states (PRD 07)."""

    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    PARTIAL = "partial"
    FAILED = "failed"
    UNSUPPORTED = "unsupported"


class JobState(str, Enum):
    """Lifecycle of an AI job."""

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
    """Source labels (PRD 18)."""

    LECTURER_SOURCE = "lecturer_source"
    STUDENT_SOURCE = "student_source"
    SUPPLEMENTARY = "supplementary"
    AI_INFERENCE = "ai_inference"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class MaterialType(str, Enum):
    """Supported material categories (PRD 07)."""

    COURSE_OUTLINE = "course_outline"
    PDF = "pdf"
    PPTX = "pptx"
    DOCX = "docx"
    IMAGE = "image"
    PAST_QUESTIONS = "past_questions"


class MasteryState(str, Enum):
    """Student-facing mastery ladder (PRD 14)."""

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
