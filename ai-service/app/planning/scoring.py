"""The priority engine.

Why one topic matters more than another right now, as a number that can be
taken apart.

Every score here is a sum of named, separately-computed signals, and each
signal that fires attaches a reason code. That structure is the whole design:
a student asking "why this?" gets the actual factors that moved the decision,
not a narrative written after the fact. It is also what makes the weights
changeable — a scoring function nobody can decompose is one nobody can tune.

The specification gives a conceptual priority order: assessment risk, then
prerequisite risk, then retrieval due, then new coverage, with student choice
overriding. Implementing that as an if/else ladder would lose every case where
two things are true at once, and those are the interesting ones. A topic that
is both a blocked prerequisite and weakly covered a week before the exam is not
"an assessment case"; it is three problems stacked, and it should outrank a
topic with any one of them. So the order is expressed as relative weights and
the signals add up.

One deliberate restraint: deadline urgency saturates. A course with the nearest
exam and solid coverage does not deserve every minute over a course with a
slightly later exam and a real gap. Beyond the critical threshold, proximity
stops climbing and the other signals decide.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from uuid import UUID

from app.planning.capacity import days_until
from app.planning.policy import PlanningPolicy, get_policy
from app.planning.schemas import (
    Assessment,
    AssessmentContext,
    CourseSnapshot,
    CoverageContext,
    DependencyContext,
    MasteryState,
    PlanningSnapshot,
    ReasonCode,
    StudentOverride,
    TopicSnapshot,
)

# Mastery states that still need teaching rather than only revisiting.
_UNLEARNED = {MasteryState.NOT_ENOUGH_EVIDENCE, MasteryState.EMERGING}

# How much learning need each mastery state represents, from 0 to 1.
_MASTERY_NEED = {
    MasteryState.NOT_ENOUGH_EVIDENCE: 0.6,
    MasteryState.EMERGING: 1.0,
    MasteryState.DEVELOPING: 0.7,
    MasteryState.SECURE: 0.3,
    MasteryState.STRONG: 0.1,
}


@dataclass
class ScoreBreakdown:
    """A priority score with its components kept separate.

    Components survive into the response so an explanation can name the two
    factors that actually decided a placement rather than listing everything
    that contributed a fraction.
    """

    total: float = 0.0
    components: dict[str, float] = field(default_factory=dict)
    reason_codes: list[ReasonCode] = field(default_factory=list)

    def add(self, name: str, value: float, reason: ReasonCode | None = None) -> None:
        if abs(value) < 0.01:
            return
        self.components[name] = round(value, 2)
        self.total = round(self.total + value, 2)
        if reason is not None and reason not in self.reason_codes:
            self.reason_codes.append(reason)

    @property
    def dominant(self) -> list[str]:
        """The components that actually decided this, largest first."""
        positive = {k: v for k, v in self.components.items() if v > 0}
        return sorted(positive, key=lambda k: positive[k], reverse=True)


@dataclass
class TopicContext:
    """Everything known about one topic at planning time.

    Derived once and reused by scoring, roadmap building and activity
    generation, so those three cannot disagree about whether a prerequisite is
    met.
    """

    course: CourseSnapshot
    topic: TopicSnapshot
    unmet_prerequisites: list[UUID] = field(default_factory=list)
    blocks: list[UUID] = field(default_factory=list)
    dependency_strength: float = 0.0
    nearest_assessment: Assessment | None = None
    days_to_assessment: int | None = None
    is_teachable: bool = True

    @property
    def is_blocked(self) -> bool:
        return bool(self.unmet_prerequisites)


def _known(topic: TopicSnapshot) -> bool:
    """Whether a topic can be treated as already learned.

    Completion is the student's own record and is taken at face value. Mastery
    is a separate, later signal: a topic can be completed and still weak, which
    is a case for review rather than for first teaching.
    """
    return topic.is_completed or topic.mastery_state not in _UNLEARNED


def build_contexts(
    course: CourseSnapshot,
    today: date,
    policy: PlanningPolicy | None = None,
) -> dict[UUID, TopicContext]:
    """Work out where every topic in a course stands."""
    active = policy or get_policy()
    by_uuid = {topic.uuid: topic for topic in course.topics}

    # Reverse edges: what each topic is holding up. A prerequisite blocking
    # four topics is worth more than one blocking none, which is the difference
    # between unblocking a course and merely studying in order.
    blocks: dict[UUID, list[UUID]] = {topic.uuid: [] for topic in course.topics}
    for topic in course.topics:
        for prerequisite in topic.prerequisite_topic_uuids:
            if prerequisite in blocks:
                blocks[prerequisite].append(topic.uuid)

    contexts: dict[UUID, TopicContext] = {}
    for topic in course.topics:
        unmet = [
            prerequisite
            for prerequisite in topic.prerequisite_topic_uuids
            if prerequisite in by_uuid and not _known(by_uuid[prerequisite])
        ]

        # Phase 3 labels every edge explicit, structural or inferred. A guess
        # must not reorder someone's revision as firmly as a stated fact.
        strength = 0.0
        for prerequisite in unmet:
            evidence = topic.prerequisite_evidence.get(str(prerequisite), "explicit")
            strength = max(
                strength,
                {
                    "explicit": active.dependency.explicit_weight,
                    "structural": active.dependency.structural_weight,
                    "inferred": active.dependency.inferred_weight,
                }.get(evidence, active.dependency.explicit_weight),
            )

        assessment, days = _nearest_assessment(course, topic, today)
        contexts[topic.uuid] = TopicContext(
            course=course,
            topic=topic,
            unmet_prerequisites=unmet,
            blocks=blocks.get(topic.uuid, []),
            dependency_strength=strength,
            nearest_assessment=assessment,
            days_to_assessment=days,
            is_teachable=active.coverage.is_teachable(topic.coverage_status),
        )

    return contexts


def _nearest_assessment(
    course: CourseSnapshot, topic: TopicSnapshot, today: date
) -> tuple[Assessment | None, int | None]:
    """The soonest future assessment this topic counts towards.

    An assessment listing specific topics applies only to those; one listing
    none is treated as covering the whole course, which is how most finals are
    recorded. Past dates are skipped here and reported separately — a deadline
    that has gone is a data problem, not a deadline of zero days.
    """
    best: Assessment | None = None
    best_days: int | None = None

    for assessment in course.assessments:
        if assessment.on_date is None:
            continue
        if (
            assessment.covers_topic_uuids
            and topic.uuid not in assessment.covers_topic_uuids
        ):
            continue

        remaining = days_until(assessment.on_date, today)
        if remaining is None or remaining < 0:
            continue
        if best_days is None or remaining < best_days:
            best, best_days = assessment, remaining

    return best, best_days


def _urgency(days: int | None, policy: PlanningPolicy) -> float:
    """How much a deadline should raise priority, from 0 to 1.

    Stepped rather than linear, and saturating at the top. Thirty days out
    versus twenty-nine changes nothing about tonight; four days versus three
    changes a great deal. A linear curve treats those identically, which is how
    a planner either ignores near deadlines or panics about distant ones.
    """
    urgency = policy.urgency
    if days is None:
        return urgency.no_deadline_multiplier
    if days <= urgency.critical_days:
        return urgency.critical_multiplier
    if days <= urgency.urgent_days:
        return urgency.urgent_multiplier
    if days <= urgency.approaching_days:
        return urgency.approaching_multiplier
    if days <= urgency.horizon_days:
        return urgency.distant_multiplier
    return urgency.distant_multiplier * 0.5


def _starvation(course: CourseSnapshot, today: date, policy: PlanningPolicy) -> float:
    """How overdue a quiet course is for any attention at all.

    Not a fairness rule. A course with no urgent need can correctly receive
    nothing for days; what it must not do is vanish for the rest of the
    semester because something else is always marginally more pressing. This
    grows slowly and is weighted as a nudge, so it breaks ties rather than
    overturning real urgency.
    """
    if course.last_studied_at is None:
        # Never studied is not the same as neglected. A course added yesterday
        # has also never been studied, and a new student has never studied
        # anything, so treating this as starvation makes the signal fire on
        # every activity in a new account and stop meaning anything. Small
        # enough to break ties and to stay below the reason-code threshold.
        return 0.3

    quiet_days = (today - course.last_studied_at.date()).days
    if quiet_days < policy.starvation.quiet_days_before_concern:
        return 0.0
    if quiet_days >= policy.starvation.quiet_days_before_urgent:
        return 1.0

    span = (
        policy.starvation.quiet_days_before_urgent
        - policy.starvation.quiet_days_before_concern
    )
    return (quiet_days - policy.starvation.quiet_days_before_concern) / max(span, 1)


def _override_match(context: TopicContext, override: StudentOverride | None) -> bool:
    """Whether the student explicitly asked for this course or topic."""
    if override is None:
        return False
    if override.topic_uuid is not None:
        return override.topic_uuid == context.topic.uuid
    if override.course_uuid is not None:
        return override.course_uuid == context.course.uuid
    return False


def score_topic(
    context: TopicContext,
    snapshot: PlanningSnapshot,
    today: date,
    policy: PlanningPolicy | None = None,
) -> ScoreBreakdown:
    """Rank one topic against everything else the student could do today."""
    active = policy or get_policy()
    weights = active.weights
    breakdown = ScoreBreakdown()
    topic = context.topic

    # Already done and not due for review: nothing to schedule.
    if topic.is_completed and not topic.retrieval_due:
        return breakdown

    # 1. Assessment risk. Proximity multiplied by how much is still unknown, so
    #    a well-covered topic before a near exam scores below a weak one.
    urgency = _urgency(context.days_to_assessment, active)
    learning_need = _MASTERY_NEED.get(topic.mastery_state, 0.5)
    if not topic.is_completed:
        breakdown.add(
            "deadline_risk",
            weights.deadline_risk * urgency * learning_need,
            ReasonCode.EXAM_APPROACHING
            if context.days_to_assessment is not None
            and context.days_to_assessment <= active.urgency.approaching_days
            else None,
        )

    if context.nearest_assessment and context.nearest_assessment.weight:
        breakdown.add(
            "assessment_importance",
            weights.assessment_importance * min(context.nearest_assessment.weight, 1.0),
            ReasonCode.ASSESSMENT_IMPORTANT,
        )

    # 2. Prerequisite risk, in two directions. Being blocked is a reason to go
    #    back; blocking others is a reason to come first.
    if context.is_blocked:
        breakdown.add(
            "prerequisite_risk",
            weights.prerequisite_risk * context.dependency_strength * 0.5,
            ReasonCode.DEPENDENCY_SEQUENCE,
        )

    if context.blocks and not _known(topic):
        bonus = min(
            active.dependency.per_blocked_topic * len(context.blocks),
            active.dependency.maximum_blocked_bonus,
        )
        breakdown.add(
            "prerequisite_impact",
            weights.prerequisite_risk * bonus,
            ReasonCode.PREREQUISITE_BLOCKER,
        )

    # 3. Retrieval due. Knowledge already built is cheap to keep and expensive
    #    to rebuild, so due review competes with new learning rather than
    #    waiting for a quiet day.
    if topic.retrieval_due:
        breakdown.add(
            "retrieval_due",
            weights.retrieval_due * max(topic.retrieval_priority, 0.5),
            ReasonCode.RETRIEVAL_DUE,
        )

    # 4. Coverage. How much of this topic the materials can actually teach.
    need = active.coverage.need_for(topic.coverage_status)
    if need > 0:
        breakdown.add(
            "coverage_need",
            weights.coverage_need * need,
            ReasonCode.NO_COVERAGE
            if not context.is_teachable
            else (ReasonCode.LOW_COVERAGE if need >= 0.5 else None),
        )

    # 5. Sequence. Earlier topics first, all else equal. A gentle slope rather
    #    than a rule, so it orders a course without freezing it.
    position = 1.0 / (1.0 + topic.sequence * 0.1)
    if not _known(topic):
        breakdown.add(
            "topic_sequence",
            weights.topic_sequence * position,
            ReasonCode.PLANNED_NEW_TOPIC if not topic.retrieval_due else None,
        )

    # 6. Starvation protection.
    starvation = _starvation(context.course, today, active)
    if starvation > 0:
        breakdown.add(
            "starvation_protection",
            weights.starvation_protection * starvation,
            # Labelled only when the course has actually been left alone.
            # Below this it is a tie-breaker, not something to tell the
            # student about.
            ReasonCode.COURSE_STARVATION_PROTECTION if starvation >= 0.6 else None,
        )

    # 7. Work the student missed rather than declined. Missing a session is a
    #    scheduling fact, and the work stays worth doing.
    if any(topic.uuid in missed.topic_uuids for missed in snapshot.missed):
        breakdown.add(
            "missed_activity",
            weights.missed_activity,
            ReasonCode.MISSED_RECOVERY,
        )

    # 8. The student's own instruction, weighted to win. Agency over one's own
    #    evening is not a signal to be balanced against others; where it forces
    #    something out, the trade-off is reported rather than applied silently.
    if _override_match(context, snapshot.override) or topic.student_priority:
        breakdown.add(
            "student_override",
            weights.student_override,
            ReasonCode.STUDENT_SELECTED,
        )

    # Costs.

    # Recently studied and not due again: repeating it crowds out work that
    # would teach something.
    if topic.last_studied_at is not None and not topic.retrieval_due:
        quiet_days = (today - topic.last_studied_at.date()).days
        if quiet_days <= 2:
            breakdown.add("repetition_penalty", -weights.repetition_penalty)
        elif quiet_days <= 5:
            breakdown.add("repetition_penalty", -weights.repetition_penalty * 0.4)

    # A course that already had a large share of the last week yields to one
    # that had none.
    if context.course.minutes_studied_last_7_days > 0:
        share = min(context.course.minutes_studied_last_7_days / 240.0, 1.0)
        breakdown.add("recent_overallocation", -weights.recent_overallocation * share)

    return breakdown


def dependency_context(context: TopicContext) -> DependencyContext:
    return DependencyContext(
        unmet_prerequisite_uuids=list(context.unmet_prerequisites),
        blocks_topic_uuids=list(context.blocks),
        evidence_strength=round(context.dependency_strength, 2),
    )


def assessment_context(context: TopicContext) -> AssessmentContext | None:
    if context.nearest_assessment is None:
        return None
    return AssessmentContext(
        assessment_uuid=context.nearest_assessment.uuid,
        title=context.nearest_assessment.title,
        on_date=context.nearest_assessment.on_date,
        days_until=context.days_to_assessment,
        weight=context.nearest_assessment.weight,
    )


def coverage_context(context: TopicContext) -> CoverageContext:
    return CoverageContext(
        status=context.topic.coverage_status,
        is_teachable=context.is_teachable,
        source_confidence=context.topic.source_confidence,
    )
