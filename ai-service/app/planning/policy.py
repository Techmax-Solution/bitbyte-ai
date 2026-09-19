"""Planning policy."""

from __future__ import annotations

from dataclasses import dataclass, field

# Bumped on any change that alters planning output.
POLICY_VERSION = "1.0.0"


@dataclass(frozen=True)
class DurationPolicy:
    """How long activities are assumed to take."""

    minimum_minutes: int = 5
    maximum_minutes: int = 45

    learn_new_topic: int = 25
    review_topic: int = 15
    prerequisite_review: int = 20
    flashcard_review: int = 10
    knowledge_check: int = 10
    topic_practice: int = 20
    cumulative_review: int = 25
    coverage_recovery: int = 5
    revision_activity: int = 20

    def for_activity(self, activity_type: str) -> int:
        """The default estimate for one kind of activity."""
        return getattr(self, activity_type, self.review_topic)


@dataclass(frozen=True)
class CapacityPolicy:
    """How much of a student's stated time the planner will actually fill."""

    buffer_fraction: float = 0.10
    maximum_buffer_minutes: int = 15
    # A session this short has no room to give; protecting it beats the estimate.
    buffer_floor_minutes: int = 30

    # No stated availability gets no invented capacity: guessing invents homework.
    default_daily_minutes: int | None = None

    def usable_minutes(self, available_minutes: int) -> tuple[int, int]:
        """Split stated availability into usable time and buffer."""
        if available_minutes <= 0:
            return 0, 0
        if available_minutes < self.buffer_floor_minutes:
            return available_minutes, 0

        buffer = min(
            int(round(available_minutes * self.buffer_fraction)),
            self.maximum_buffer_minutes,
        )
        return available_minutes - buffer, buffer


@dataclass(frozen=True)
class MissionPolicy:
    """The shape of a day's mission."""

    maximum_activities: int = 6
    minimum_activities: int = 1
    maximum_courses: int = 4
    context_switch_penalty_minutes: float = 4.0

    # Stops one urgent course consuming a session when other work is due.
    maximum_course_share: float = 0.6


@dataclass(frozen=True)
class PriorityWeights:
    """What the planner cares about, and how much."""

    deadline_risk: float = 30.0
    prerequisite_risk: float = 25.0
    retrieval_due: float = 20.0
    coverage_need: float = 15.0
    assessment_importance: float = 10.0
    topic_sequence: float = 8.0
    starvation_protection: float = 12.0
    missed_activity: float = 10.0
    student_override: float = 100.0

    # Costs.
    repetition_penalty: float = 15.0
    recent_overallocation: float = 10.0
    poor_time_fit: float = 8.0


@dataclass(frozen=True)
class UrgencyPolicy:
    """How sharply a deadline raises priority as it approaches."""

    critical_days: int = 3
    urgent_days: int = 7
    approaching_days: int = 14
    horizon_days: int = 30

    critical_multiplier: float = 1.0
    urgent_multiplier: float = 0.75
    approaching_multiplier: float = 0.45
    distant_multiplier: float = 0.2

    # Planning continues on coverage and sequence, with less deadline pressure.
    no_deadline_multiplier: float = 0.15


@dataclass(frozen=True)
class StarvationPolicy:
    """When a quiet course starts to deserve attention on its own account."""

    quiet_days_before_concern: int = 7
    quiet_days_before_urgent: int = 14
    # Ignored for courses that are archived, paused, or past their assessment.
    applies_to_active_only: bool = True


@dataclass(frozen=True)
class DependencyPolicy:
    """How much a prerequisite edge is allowed to move a plan."""

    explicit_weight: float = 1.0
    structural_weight: float = 0.6
    inferred_weight: float = 0.3

    # Unblocking a course is worth more than studying in order.
    per_blocked_topic: float = 0.15
    maximum_blocked_bonus: float = 0.75


@dataclass(frozen=True)
class CoveragePolicy:
    """What each Phase 3 coverage state means for planning."""

    # How badly each state needs attention, from 0 to 1.
    need: dict[str, float] = field(
        default_factory=lambda: {
            "missing": 1.0,
            "mention_only": 0.85,
            "low_confidence": 0.7,
            "conflicting": 0.6,
            "limited": 0.5,
            "adequate": 0.2,
            "strong": 0.05,
        }
    )

    # These produce coverage recovery actions rather than lessons.
    unteachable: frozenset[str] = frozenset({"missing", "mention_only"})

    # A lesson is possible, but the planner should say the material is thin.
    thin: frozenset[str] = frozenset({"low_confidence", "conflicting", "limited"})

    def need_for(self, coverage_status: str) -> float:
        return self.need.get(coverage_status, 0.5)

    def is_teachable(self, coverage_status: str) -> bool:
        return coverage_status not in self.unteachable


@dataclass(frozen=True)
class PlanningPolicy:
    """The complete set of planning decisions, versioned as one value."""

    version: str = POLICY_VERSION
    duration: DurationPolicy = field(default_factory=DurationPolicy)
    capacity: CapacityPolicy = field(default_factory=CapacityPolicy)
    mission: MissionPolicy = field(default_factory=MissionPolicy)
    weights: PriorityWeights = field(default_factory=PriorityWeights)
    urgency: UrgencyPolicy = field(default_factory=UrgencyPolicy)
    starvation: StarvationPolicy = field(default_factory=StarvationPolicy)
    dependency: DependencyPolicy = field(default_factory=DependencyPolicy)
    coverage: CoveragePolicy = field(default_factory=CoveragePolicy)


DEFAULT_POLICY = PlanningPolicy()


def get_policy() -> PlanningPolicy:
    """The policy in force."""
    return DEFAULT_POLICY
