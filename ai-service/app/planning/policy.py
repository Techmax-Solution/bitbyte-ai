"""Planning policy.

Every number the planner uses, in one place, under a version.

Scattering constants through the planning code would make two things
impossible, and both of them matter more here than in the phases before it.
A plan is a claim about how someone should spend their week, so when a student
asks why their Tuesday changed, the answer has to be reconstructable from the
policy that produced it — which means the policy has to be a value that can be
stored alongside the plan, not a set of literals compiled into functions.

And these weights are wrong. Not carelessly wrong, but wrong in the way any
first guess about human behaviour is wrong: nobody yet knows whether an exam
eight days out should outrank a broken prerequisite, or how much a student
really loses switching between courses. Those answers come from watching real
students, and the only way to get them is to change the numbers and compare.
That needs versions.

`POLICY_VERSION` is bumped whenever a change alters output, so a plan generated
last month stays explainable under the policy that generated it rather than
being reinterpreted under today's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Bumped on any change that alters planning output.
POLICY_VERSION = "1.0.0"


@dataclass(frozen=True)
class DurationPolicy:
    """How long activities are assumed to take.

    Starting estimates, not measurements. `duration.py` applies calibration on
    top of these once real completion data exists, which is why they are a
    policy value rather than constants: the whole point is that they move.

    `minimum_minutes` is the floor below which an activity stops being worth
    scheduling. A four-minute slot is an interruption rather than a study
    session, and a plan made of them is the fragmentation the specification
    warns about.
    """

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
    """How much of a student's stated time the planner will actually fill.

    Buffer exists because estimates are wrong and sessions overrun. Filling a
    stated 120 minutes with exactly 120 minutes of work produces a plan that
    fails on contact with a slow start or a hard example, and a plan that fails
    every day stops being believed.

    It is a fraction rather than a fixed subtraction because the specification
    is explicit that a short session must not be destroyed by buffer: ten
    minutes off a two-hour session is prudent, while ten minutes off a
    twenty-minute session removes half of it. `maximum_buffer_minutes` caps the
    fraction so a long session does not lose an unreasonable block either.
    """

    buffer_fraction: float = 0.10
    maximum_buffer_minutes: int = 15
    # Below this, no buffer is taken at all. A session this short has no room
    # to give, and protecting it matters more than protecting the estimate.
    buffer_floor_minutes: int = 30

    # A student with no stated availability gets no invented capacity. The
    # planner returns `availability_required` instead, because guessing here
    # means inventing homework.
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
    """The shape of a day's mission.

    `maximum_activities` keeps the next action obvious. Internal planning is
    granular, and exposing all of it turns a mission into a to-do list nobody
    reads; the specification asks for a small, understandable plan rather than
    fifteen microtasks.

    `context_switch_penalty_minutes` is charged per additional course rather
    than per activity, so two activities in one course cost nothing extra while
    spreading the same time over five courses is expensive. It is a scoring
    cost, not real time subtracted from the day.
    """

    maximum_activities: int = 6
    minimum_activities: int = 1
    maximum_courses: int = 4
    context_switch_penalty_minutes: float = 4.0

    # Time given to one course in one mission, as a fraction of usable time.
    # Stops a single urgent course consuming an entire session when other work
    # is genuinely due.
    maximum_course_share: float = 0.6


@dataclass(frozen=True)
class PriorityWeights:
    """What the planner cares about, and how much.

    These are the conceptual signals from the specification, made explicit.
    Deliberately readable as a sentence: deadline risk matters roughly twice
    what a coverage gap does, and starvation protection is a nudge rather than
    a force.

    The negative weights are costs, subtracted rather than added, and they are
    what stops the planner producing a technically optimal plan nobody could
    follow.
    """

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
    """How sharply a deadline raises priority as it approaches.

    Deliberately not linear. An exam moving from 30 days out to 29 changes
    almost nothing about what a student should do tonight; moving from 4 days
    to 3 changes a great deal. A linear curve treats those two the same, which
    is how a planner ends up either ignoring near deadlines or panicking about
    distant ones.

    The specification is also explicit that proximity must not dominate: a
    course with the nearest exam and good coverage does not deserve every
    minute over a course with a slightly later exam and a real gap. So urgency
    saturates — beyond `critical_days` it stops climbing, and coverage and
    prerequisite signals decide between two urgent courses.
    """

    critical_days: int = 3
    urgent_days: int = 7
    approaching_days: int = 14
    horizon_days: int = 30

    critical_multiplier: float = 1.0
    urgent_multiplier: float = 0.75
    approaching_multiplier: float = 0.45
    distant_multiplier: float = 0.2

    # Applied when a course has no assessment date at all. Planning continues
    # on coverage and sequence; it simply carries less deadline pressure.
    no_deadline_multiplier: float = 0.15


@dataclass(frozen=True)
class StarvationPolicy:
    """When a quiet course starts to deserve attention on its own account.

    Fairness here is not equal time. A course with no urgent need can
    correctly receive nothing for days. What it must not do is disappear for
    the rest of the semester because something else is always slightly more
    urgent, which is what a pure priority ranking does on its own.
    """

    quiet_days_before_concern: int = 7
    quiet_days_before_urgent: int = 14
    # Ignored for courses that are archived, paused, or past their assessment.
    applies_to_active_only: bool = True


@dataclass(frozen=True)
class DependencyPolicy:
    """How much a prerequisite edge is allowed to move a plan.

    Phase 3 labels each edge as explicit, structural or inferred. Treating them
    alike would let a guess reorder someone's revision as firmly as a sentence
    the lecturer wrote, so the weaker the evidence, the softer the effect.
    """

    explicit_weight: float = 1.0
    structural_weight: float = 0.6
    inferred_weight: float = 0.3

    # Extra weight per topic blocked downstream. A prerequisite holding up four
    # topics is worth more than one holding up none, which is the difference
    # between unblocking a course and studying in order.
    per_blocked_topic: float = 0.15
    maximum_blocked_bonus: float = 0.75


@dataclass(frozen=True)
class CoveragePolicy:
    """What each Phase 3 coverage state means for planning.

    The load-bearing entry is `missing`. A topic the syllabus confirms but no
    material teaches cannot be studied, and scheduling a lesson for it would
    mean generating content from nothing — the exact failure Phases 1 to 3 were
    built to prevent. It becomes a coverage recovery action instead: ask the
    student for material, and do not count it as study time.
    """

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

    # States with too little material to teach from. These produce coverage
    # recovery actions rather than lessons.
    unteachable: frozenset[str] = frozenset({"missing", "mention_only"})

    # States where a lesson is possible but the planner should say the
    # material is thin.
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
    """The policy in force.

    A function rather than a bare constant so that per-institution or
    experimental policies can be selected later without every call site
    changing.
    """
    return DEFAULT_POLICY
