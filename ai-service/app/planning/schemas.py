"""Planning contracts.

What Laravel sends, and what it gets back.

The whole planning snapshot arrives in the request. Availability, assessment
dates, confirmed course maps, what the student has already done — Laravel owns
all of it, and the alternative would be the AI service keeping its own copy and
the two drifting apart. A planner working from a stale mirror of someone's
timetable produces confident plans for a week that no longer exists.

So the service is stateless about planning inputs. It stores only its own
proposals, for audit, idempotency and diffing, which is the same division
Phase 3 drew for course maps.

Three planning objects, deliberately not collapsed into one:

**Roadmap** - the learning sequence inside one course. Long-lived, revised when
the course changes.

**StudentPlan** - how one student's limited time is divided across every active
course. Revised when priorities move.

**Mission** - what to do today, bounded by today's actual capacity.

A roadmap is not a calendar and a mission is not a roadmap. Merging them is how
a planner ends up scheduling a semester minute by minute, which is both wrong
on the first day and impossible to revise on the second.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

# Bumped when planning output changes shape or meaning.
PLANNER_VERSION = "1.0.0"


class ActivityType(str, Enum):
    """What a student would actually do.

    Content for most of these arrives in later phases. Phase 4 needs only the
    planning contract: what kind of work it is, how long it takes, and why it
    was chosen.
    """

    LEARN_NEW_TOPIC = "learn_new_topic"
    REVIEW_TOPIC = "review_topic"
    PREREQUISITE_REVIEW = "prerequisite_review"
    FLASHCARD_REVIEW = "flashcard_review"
    KNOWLEDGE_CHECK = "knowledge_check"
    TOPIC_PRACTICE = "topic_practice"
    CUMULATIVE_REVIEW = "cumulative_review"
    REVISION_ACTIVITY = "revision_activity"
    # Not study. The material to teach this topic does not exist yet, and the
    # useful next action is to add some.
    COVERAGE_RECOVERY = "coverage_recovery"


class ReasonCode(str, Enum):
    """Why an activity was chosen.

    Every material planning decision carries at least one. They are the
    difference between a planner that can be questioned and one that can only
    be trusted or ignored, and they are what the human-readable explanation is
    generated from — never the other way round.
    """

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
    """Why a plan differs from the one before it.

    Stored so a change can be explained as something that happened rather than
    as "the AI changed its mind".
    """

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
    """How well a topic is known.

    Phase 8 supplies these properly. Phase 4 accepts them now so that the
    planner does not need rebuilding when it does.

    `NOT_ENOUGH_EVIDENCE` is the default and must not be read as "knows
    nothing". A new student has no evidence about anything, and planning as
    though they were uniformly ignorant would produce a semester of remedial
    work nobody needs.
    """

    NOT_ENOUGH_EVIDENCE = "not_enough_evidence"
    EMERGING = "emerging"
    DEVELOPING = "developing"
    SECURE = "secure"
    STRONG = "strong"


class SkipReason(str, Enum):
    """Why a student skipped something, when the product asked.

    Used to decide what to do with the activity, and nothing else. A skip is a
    scheduling signal, not evidence about the student.
    """

    NOT_ENOUGH_TIME = "not_enough_time"
    ALREADY_KNOW_THIS = "already_know_this"
    NOT_RELEVANT = "not_relevant"
    NEED_MATERIAL = "need_material"
    PREFER_LATER = "prefer_later"
    OTHER = "other"


# --- input: what Laravel sends ----------------------------------------------------


class DayAvailability(BaseModel):
    """Study time on one weekday.

    `weekday` follows Python's convention, Monday being 0.
    """

    model_config = ConfigDict(frozen=True)

    weekday: int = Field(ge=0, le=6)
    minutes: int = Field(ge=0, le=1440)
    window_start: str | None = None
    window_end: str | None = None


class AvailabilityException(BaseModel):
    """A named day that differs from the usual pattern.

    Covers both "only 30 minutes tonight" and "away all weekend". A zero here
    is a real answer, which is why it is a distinct field from the weekly
    pattern rather than an edit to it.
    """

    model_config = ConfigDict(frozen=True)

    on_date: date
    minutes: int = Field(ge=0, le=1440)
    note: str = ""


class StudentAvailability(BaseModel):
    """When a student can study, and for how long.

    An empty `weekly` is not zero capacity, it is an unanswered question. The
    planner reports `availability_required` rather than inventing a default,
    because a guess here becomes homework somebody never agreed to.
    """

    weekly: list[DayAvailability] = Field(default_factory=list)
    exceptions: list[AvailabilityException] = Field(default_factory=list)
    blocked_dates: list[date] = Field(default_factory=list)
    # Changes when the student edits their schedule, so a plan can record which
    # version of their availability it was built against.
    version: int = 1

    @property
    def is_configured(self) -> bool:
        return any(day.minutes > 0 for day in self.weekly)


class Assessment(BaseModel):
    """Something the student is working towards.

    A list rather than one date per course: a course has quizzes, a midterm, a
    project and a final, and a schema allowing only one exam date forces the
    product to lie about three of them.
    """

    model_config = ConfigDict(frozen=True)

    uuid: UUID
    title: str = ""
    on_date: date | None = None
    # Relative weight where the institution publishes it. Absent is common and
    # is handled by planning on proximity alone.
    weight: float | None = None
    covers_topic_uuids: list[UUID] = Field(default_factory=list)


class TopicSnapshot(BaseModel):
    """One topic of a confirmed course map, as Laravel holds it.

    Carries the Phase 3 judgements the planner depends on, plus the later-phase
    signals it is designed to accept before they exist.
    """

    uuid: UUID
    title: str
    sequence: int = 0
    prerequisite_topic_uuids: list[UUID] = Field(default_factory=list)
    # Phase 3 labels each edge explicit, structural or inferred. Keyed by
    # prerequisite uuid so a guess can move the plan less than a stated fact.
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
    """One course as Laravel holds it.

    `map_confirmed` matters. A roadmap built from an unconfirmed AI proposal is
    a plan built on a guess, and it must be reported as lower confidence rather
    than presented as the student's course.
    """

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
    """Work the student finished, as Laravel recorded it.

    Actual minutes are carried where known so duration estimates can be
    calibrated against what really happened rather than staying a guess
    forever.
    """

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
    """An explicit instruction from the student.

    Students keep agency over their own time. An override is generally obeyed,
    and where it forces something out of the plan the trade-off is reported
    rather than applied silently.
    """

    model_config = ConfigDict(frozen=True)

    course_uuid: UUID | None = None
    topic_uuid: UUID | None = None
    # Replaces today's stated availability when the student says so.
    available_minutes: int | None = None
    exclude_course_uuids: list[UUID] = Field(default_factory=list)
    note: str = ""


class PlanningSnapshot(BaseModel):
    """Everything the planner needs, in one request.

    `for_date` is the student's local calendar day and must be computed in
    their timezone by the caller or derived here from `timezone`. A mission
    generated at 23:50 in one zone and 00:10 in another has to be the same
    mission, and server-local dates cannot deliver that.
    """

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

    # Set by Laravel when a mission is already under way. The planner leaves it
    # alone and applies changes to what comes next.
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
    # True when the topic is in scope but no material teaches it. The action is
    # to add material, not to study, and it must never be counted as study time.
    is_coverage_recovery: bool = False

    planner_version: str = PLANNER_VERSION
    policy_version: str = ""


class Mission(BaseModel):
    """What to do today, inside today's actual capacity.

    A student-level object. One mission covers every course, because a student
    has one evening rather than one evening per course.

    The invariant the whole phase exists to protect:
    `planned_minutes + buffer_minutes <= available_minutes`.
    """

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
    """One step in a course's learning sequence.

    Priority and ordering, not a calendar slot. A roadmap says what comes next
    and roughly when it should happen; the mission decides which of it happens
    today.
    """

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
    """The learning sequence for one course.

    `confidence` falls when the course map is unconfirmed. A roadmap over an
    unverified AI proposal is still useful and must not be presented with the
    authority of one the student checked.
    """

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
    """What the week holds, against what it needs.

    `shortfall_minutes` is stated rather than hidden. A planner that quietly
    drops the excess and calls the week complete is lying by omission, and the
    student finds out at the exam.
    """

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
    """The complete proposal for one student.

    Carries the three planning levels together without merging them: roadmaps
    per course, allocation across courses, and one mission for today.
    """

    uuid: UUID = Field(default_factory=uuid4)
    student_uuid: UUID
    semester_uuid: UUID | None = None

    capacity: CapacityReport = Field(default_factory=CapacityReport)
    roadmaps: list[CourseRoadmap] = Field(default_factory=list)
    course_allocations: list[CourseAllocation] = Field(default_factory=list)
    today_mission: Mission | None = None

    changes: list[PlanChange] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    # Identifies the inputs this plan was built from, so an identical rerun is
    # recognisable and a plan stays traceable to what caused it.
    input_snapshot_hash: str = ""
    planner_version: str = PLANNER_VERSION
    policy_version: str = ""
    plan_version: int = 1
    generated_at: datetime | None = None

    @property
    def requires_availability(self) -> bool:
        return self.capacity.status is CapacityStatus.NO_AVAILABILITY
