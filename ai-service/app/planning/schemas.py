"""Planning contracts."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

# Bumped when planning output changes shape or meaning.
PLANNER_VERSION = "1.0.0"


class ActivityType(str, Enum):
    """What a student would actually do."""

    LEARN_NEW_TOPIC = "learn_new_topic"
    REVIEW_TOPIC = "review_topic"
    PREREQUISITE_REVIEW = "prerequisite_review"
    FLASHCARD_REVIEW = "flashcard_review"
    KNOWLEDGE_CHECK = "knowledge_check"
    TOPIC_PRACTICE = "topic_practice"
    CUMULATIVE_REVIEW = "cumulative_review"
    REVISION_ACTIVITY = "revision_activity"
    # Not study: the useful next action is to add material.
    COVERAGE_RECOVERY = "coverage_recovery"


class ReasonCode(str, Enum):
    """Why an activity was chosen."""

    EXAM_APPROACHING = "exam_approaching"
    PREREQUISITE_BLOCKER = "prerequisite_blocker"
    LOW_COVERAGE = "low_coverage"
    NO_COVERAGE = "no_coverage"
    RETRIEVAL_DUE = "retrieval_due"
    PLANNED_NEW_TOPIC = "planned_new_topic"
    MISSED_RECOVERY = "missed_recovery"
    RECENT_WEAK_EVIDENCE = "recent_weak_evidence"
    HIGH_PRIORITY_SCOPE = "high_priority_scope"
    STUDENT_SELECTED = "student_selected"
    COURSE_STARVATION_PROTECTION = "course_starvation_protection"
    DEPENDENCY_SEQUENCE = "dependency_sequence"
    ASSESSMENT_IMPORTANT = "assessment_important"
    FITS_AVAILABLE_TIME = "fits_available_time"


class PlanChangeReason(str, Enum):
    """Why a plan differs from the one before it."""

    ASSESSMENT_DATE_CHANGED = "assessment_date_changed"
    AVAILABILITY_CHANGED = "availability_changed"
    NEW_MATERIAL_ADDED = "new_material_added"
    COVERAGE_GAP_DETECTED = "coverage_gap_detected"
    TOPIC_COMPLETED = "topic_completed"
    PREREQUISITE_RISK = "prerequisite_risk"
    MISSION_MISSED = "mission_missed"
    MISSION_PARTIAL = "mission_partial"
    NEW_EVIDENCE = "new_evidence"
    RETRIEVAL_DUE = "retrieval_due"
    STUDENT_OVERRIDE = "student_override"
    COURSE_ADDED = "course_added"
    COURSE_ARCHIVED = "course_archived"


class CapacityStatus(str, Enum):
    """Whether the week's work fits the week's time."""

    COMFORTABLE = "comfortable"
    TIGHT = "tight"
    SHORTFALL = "shortfall"
    NO_AVAILABILITY = "no_availability"


class CourseState(str, Enum):
    """Whether a course should be planned for at all."""

    ACTIVE = "active"
    PAUSED = "paused"
    ARCHIVED = "archived"


class MasteryState(str, Enum):
    """How well a topic is known."""

    NOT_ENOUGH_EVIDENCE = "not_enough_evidence"
    EMERGING = "emerging"
    DEVELOPING = "developing"
    SECURE = "secure"
    STRONG = "strong"


class SkipReason(str, Enum):
    """Why a student skipped something, when the product asked."""

    NOT_ENOUGH_TIME = "not_enough_time"
    ALREADY_KNOW_THIS = "already_know_this"
    NOT_RELEVANT = "not_relevant"
    NEED_MATERIAL = "need_material"
    PREFER_LATER = "prefer_later"
    OTHER = "other"


# --- input: what Laravel sends ----------------------------------------------------


class DayAvailability(BaseModel):
    """Study time on one weekday."""

    model_config = ConfigDict(frozen=True)

    weekday: int = Field(ge=0, le=6)
    minutes: int = Field(ge=0, le=1440)
    window_start: str | None = None
    window_end: str | None = None


class AvailabilityException(BaseModel):
    """A named day that differs from the usual pattern."""

    model_config = ConfigDict(frozen=True)

    on_date: date
    minutes: int = Field(ge=0, le=1440)
    note: str = ""


class StudentAvailability(BaseModel):
    """When a student can study, and for how long."""

    weekly: list[DayAvailability] = Field(default_factory=list)
    exceptions: list[AvailabilityException] = Field(default_factory=list)
    blocked_dates: list[date] = Field(default_factory=list)
    # So a plan records which version of their availability it was built against.
    version: int = 1

    @property
    def is_configured(self) -> bool:
        return any(day.minutes > 0 for day in self.weekly)


class Assessment(BaseModel):
    """Something the student is working towards."""

    model_config = ConfigDict(frozen=True)

    uuid: UUID
    title: str = ""
    on_date: date | None = None
    # Absent is common, and handled by planning on proximity alone.
    weight: float | None = None
    covers_topic_uuids: list[UUID] = Field(default_factory=list)


class TopicSnapshot(BaseModel):
    """One topic of a confirmed course map, as Laravel holds it."""

    uuid: UUID
    title: str
    sequence: int = 0
    prerequisite_topic_uuids: list[UUID] = Field(default_factory=list)
    # Keyed by prerequisite uuid, so a guess moves the plan less than a fact.
    prerequisite_evidence: dict[str, str] = Field(default_factory=dict)

    coverage_status: str = "adequate"
    source_confidence: float = 0.0

    # Phase 8 fills these in. Defaults are the honest "nothing known yet".
    mastery_state: MasteryState = MasteryState.NOT_ENOUGH_EVIDENCE
    mastery_confidence: float = 0.0
    last_studied_at: datetime | None = None

    # Phase 6 fills these in.
    next_review_at: datetime | None = None
    retrieval_due: bool = False
    retrieval_priority: float = 0.0

    is_completed: bool = False
    student_priority: bool = False


class CourseSnapshot(BaseModel):
    """One course as Laravel holds it."""

    uuid: UUID
    title: str
    state: CourseState = CourseState.ACTIVE
    map_confirmed: bool = False
    course_map_version: int = 0

    topics: list[TopicSnapshot] = Field(default_factory=list)
    assessments: list[Assessment] = Field(default_factory=list)

    last_studied_at: datetime | None = None
    minutes_studied_last_7_days: int = 0

    @property
    def is_plannable(self) -> bool:
        return self.state is CourseState.ACTIVE


class CompletedActivity(BaseModel):
    """Work the student finished, as Laravel recorded it."""

    model_config = ConfigDict(frozen=True)

    activity_uuid: UUID
    course_uuid: UUID
    topic_uuid: UUID | None = None
    activity_type: ActivityType
    completed_on: date
    estimated_minutes: int = 0
    actual_minutes: int | None = None


class SkippedActivity(BaseModel):
    """Work the student passed over."""

    model_config = ConfigDict(frozen=True)

    activity_uuid: UUID
    course_uuid: UUID
    topic_uuid: UUID | None = None
    activity_type: ActivityType
    skipped_on: date
    reason: SkipReason | None = None


class MissedMission(BaseModel):
    """A day that went by without its mission being started."""

    model_config = ConfigDict(frozen=True)

    mission_uuid: UUID
    on_date: date
    planned_minutes: int = 0
    topic_uuids: list[UUID] = Field(default_factory=list)


class StudentOverride(BaseModel):
    """An explicit instruction from the student."""

    model_config = ConfigDict(frozen=True)

    course_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    # Replaces today's stated availability when the student says so.
    available_minutes: int | None = None
    exclude_course_uuids: list[UUID] = Field(default_factory=list)
    note: str = ""


class PlanningSnapshot(BaseModel):
    """Everything the planner needs, in one request."""

    student_uuid: UUID
    semester_uuid: UUID | None = None
    timezone: str = "UTC"
    for_date: date | None = None

    availability: StudentAvailability = Field(default_factory=StudentAvailability)
    courses: list[CourseSnapshot] = Field(default_factory=list)

    completed: list[CompletedActivity] = Field(default_factory=list)
    skipped: list[SkippedActivity] = Field(default_factory=list)
    missed: list[MissedMission] = Field(default_factory=list)
    override: StudentOverride | None = None

    # The planner leaves it alone and applies changes to what comes next.
    active_mission_uuid: UUID | None = None

    @property
    def active_courses(self) -> list[CourseSnapshot]:
        return [course for course in self.courses if course.is_plannable]


# --- output: what the planner proposes ---------------------------------------------


class DependencyContext(BaseModel):
    """What a topic sits behind, and what sits behind it."""

    model_config = ConfigDict(frozen=True)

    unmet_prerequisite_uuids: list[UUID] = Field(default_factory=list)
    blocks_topic_uuids: list[UUID] = Field(default_factory=list)
    evidence_strength: float = 0.0


class AssessmentContext(BaseModel):
    """The deadline a piece of work is running towards."""

    model_config = ConfigDict(frozen=True)

    assessment_uuid: UUID | None = None
    title: str = ""
    on_date: date | None = None
    days_until: int | None = None
    weight: float | None = None


class CoverageContext(BaseModel):
    """What the materials can actually teach about a topic."""

    model_config = ConfigDict(frozen=True)

    status: str = "adequate"
    is_teachable: bool = True
    source_confidence: float = 0.0


class PlannedActivity(BaseModel):
    """One thing to do, with everything needed to justify it."""

    uuid: UUID = Field(default_factory=uuid4)
    course_uuid: UUID
    course_title: str = ""
    topic_uuid: UUID | None = None
    topic_title: str = ""

    activity_type: ActivityType
    estimated_minutes: int
    priority: float = 0.0
    sequence: int = 0

    reason_codes: list[ReasonCode] = Field(default_factory=list)
    reason_summary: str = ""
    expected_effect: str = ""

    dependency_context: DependencyContext | None = None
    assessment_context: AssessmentContext | None = None
    coverage_context: CoverageContext | None = None

    is_optional: bool = False
    # Add material, not study, and never counted as study time.
    is_coverage_recovery: bool = False

    planner_version: str = PLANNER_VERSION
    policy_version: str = ""


class Mission(BaseModel):
    """What to do today, inside today's actual capacity."""

    uuid: UUID = Field(default_factory=uuid4)
    student_uuid: UUID
    on_date: date

    available_minutes: int = 0
    planned_minutes: int = 0
    buffer_minutes: int = 0

    activities: list[PlannedActivity] = Field(default_factory=list)
    optional_activities: list[PlannedActivity] = Field(default_factory=list)

    reason_summary: str = ""
    capacity_status: CapacityStatus = CapacityStatus.COMFORTABLE
    warnings: list[str] = Field(default_factory=list)

    planner_version: str = PLANNER_VERSION
    policy_version: str = ""
    generated_at: datetime | None = None

    @property
    def total_committed_minutes(self) -> int:
        """Required work plus buffer. Optional work is excluded by definition."""
        return self.planned_minutes + self.buffer_minutes

    @property
    def course_uuids(self) -> list[UUID]:
        seen: list[UUID] = []
        for activity in self.activities:
            if activity.course_uuid not in seen:
                seen.append(activity.course_uuid)
        return seen

    @property
    def fits_capacity(self) -> bool:
        return self.total_committed_minutes <= self.available_minutes


class RoadmapItem(BaseModel):
    """One step in a course's learning sequence."""

    uuid: UUID = Field(default_factory=uuid4)
    course_uuid: UUID
    topic_uuid: UUID
    topic_title: str = ""

    activity_type: ActivityType = ActivityType.LEARN_NEW_TOPIC
    priority: float = 0.0
    sequence: int = 0
    estimated_minutes: int = 0

    earliest_recommended_date: date | None = None
    latest_recommended_date: date | None = None

    reason_codes: list[ReasonCode] = Field(default_factory=list)
    dependency_context: DependencyContext | None = None
    coverage_context: CoverageContext | None = None
    assessment_context: AssessmentContext | None = None

    is_blocked: bool = False
    blocked_reason: str = ""


class CourseRoadmap(BaseModel):
    """The learning sequence for one course."""

    course_uuid: UUID
    course_title: str = ""
    map_confirmed: bool = False
    confidence: float = 0.0

    items: list[RoadmapItem] = Field(default_factory=list)
    total_estimated_minutes: int = 0
    blocked_item_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class CourseAllocation(BaseModel):
    """How much of the week one course is getting, and why."""

    model_config = ConfigDict(frozen=True)

    course_uuid: UUID
    course_title: str = ""
    allocated_minutes: int = 0
    priority: float = 0.0
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    deferred_minutes: int = 0


class PlanChange(BaseModel):
    """One difference between plan versions."""

    model_config = ConfigDict(frozen=True)

    reason: PlanChangeReason
    course_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    topic_title: str = ""
    before: str | None = None
    after: str | None = None
    detail: str = ""


class CapacityReport(BaseModel):
    """What the week holds, against what it needs."""

    weekly_available_minutes: int = 0
    weekly_usable_minutes: int = 0
    required_high_priority_minutes: int = 0
    shortfall_minutes: int = 0
    status: CapacityStatus = CapacityStatus.COMFORTABLE
    study_days_per_week: int = 0

    @property
    def has_shortfall(self) -> bool:
        return self.shortfall_minutes > 0


class StudentPlan(BaseModel):
    """The complete proposal for one student."""

    uuid: UUID = Field(default_factory=uuid4)
    student_uuid: UUID
    semester_uuid: UUID | None = None

    capacity: CapacityReport = Field(default_factory=CapacityReport)
    roadmaps: list[CourseRoadmap] = Field(default_factory=list)
    course_allocations: list[CourseAllocation] = Field(default_factory=list)
    today_mission: Mission | None = None

    changes: list[PlanChange] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    # So an identical rerun is recognisable and a plan stays traceable.
    input_snapshot_hash: str = ""
    planner_version: str = PLANNER_VERSION
    policy_version: str = ""
    plan_version: int = 1
    generated_at: datetime | None = None

    @property
    def requires_availability(self) -> bool:
        return self.capacity.status is CapacityStatus.NO_AVAILABILITY
