"""The priority engine."""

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
    """A priority score with its components kept separate."""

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
    """Everything known about one topic at planning time."""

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
    """Whether a topic can be treated as already learned."""
    return topic.is_completed or topic.mastery_state not in _UNLEARNED


def build_contexts(
    course: CourseSnapshot,
    today: date,
    policy: PlanningPolicy | None = None,
) -> dict[UUID, TopicContext]:
    """Work out where every topic in a course stands."""
    active = policy or get_policy()
    by_uuid = {topic.uuid: topic for topic in course.topics}

    # What each topic holds up: unblocking a course beats studying in order.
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

        # A guess must not reorder revision as firmly as a stated fact.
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
    """The soonest future assessment this topic counts towards."""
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
    """How much a deadline should raise priority, from 0 to 1."""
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
    """How overdue a quiet course is for any attention at all."""
    if course.last_studied_at is None:
        # Never studied is not neglected: a new account would fire this everywhere.
        # Small enough to break ties and stay below the reason-code threshold.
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

    # 1. Assessment risk: proximity times how much is still unknown.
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

    # 2. Prerequisite risk: being blocked, and blocking others.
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

    # 3. Retrieval due: keeping knowledge is cheaper than rebuilding it.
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

    # 5. Sequence: a gentle slope, so it orders a course without freezing it.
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
            # Below this it is a tie-breaker, not something to tell the student.
            ReasonCode.COURSE_STARVATION_PROTECTION if starvation >= 0.6 else None,
        )

    # 7. Missed, not declined. The work stays worth doing.
    if any(topic.uuid in missed.topic_uuids for missed in snapshot.missed):
        breakdown.add(
            "missed_activity",
            weights.missed_activity,
            ReasonCode.MISSED_RECOVERY,
        )

    # 8. Agency wins; where it forces something out, the trade-off is reported.
    if _override_match(context, snapshot.override) or topic.student_priority:
        breakdown.add(
            "student_override",
            weights.student_override,
            ReasonCode.STUDENT_SELECTED,
        )

    # Costs.

    # Repeating it crowds out work that would teach something.
    if topic.last_studied_at is not None and not topic.retrieval_due:
        quiet_days = (today - topic.last_studied_at.date()).days
        if quiet_days <= 2:
            breakdown.add("repetition_penalty", -weights.repetition_penalty)
        elif quiet_days <= 5:
            breakdown.add("repetition_penalty", -weights.repetition_penalty * 0.4)

    # A course that had a large share of the week yields to one that had none.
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
