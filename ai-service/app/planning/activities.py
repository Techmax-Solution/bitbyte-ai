"""Candidate activities."""

from __future__ import annotations

import structlog

from app.planning.policy import PlanningPolicy, get_policy
from app.planning.schemas import (
    ActivityType,
    MasteryState,
    PlannedActivity,
    PlanningSnapshot,
    ReasonCode,
)
from app.planning.scoring import (
    ScoreBreakdown,
    TopicContext,
    assessment_context,
    coverage_context,
    dependency_context,
)

logger = structlog.get_logger(__name__)

# Met before, so review is the right shape of work rather than first teaching.
_ALREADY_MET = {
    MasteryState.DEVELOPING,
    MasteryState.SECURE,
    MasteryState.STRONG,
}


def choose_activity_type(
    context: TopicContext, policy: PlanningPolicy | None = None
) -> ActivityType:
    """What kind of work this topic needs next."""
    active = policy or get_policy()
    topic = context.topic

    # No material can teach this. The next useful action is to add some.
    if not active.coverage.is_teachable(topic.coverage_status):
        return ActivityType.COVERAGE_RECOVERY

    # Knowledge already built is cheap to keep and expensive to rebuild.
    if topic.retrieval_due:
        return (
            ActivityType.FLASHCARD_REVIEW
            if topic.mastery_state in {MasteryState.SECURE, MasteryState.STRONG}
            else ActivityType.REVIEW_TOPIC
        )

    # Distinct from first teaching: what it holds up needs it solid.
    if context.blocks and topic.mastery_state is MasteryState.DEVELOPING:
        return ActivityType.PREREQUISITE_REVIEW

    if topic.is_completed:
        return ActivityType.TOPIC_PRACTICE

    if topic.mastery_state in _ALREADY_MET:
        return (
            ActivityType.TOPIC_PRACTICE
            if topic.mastery_state is MasteryState.DEVELOPING
            else ActivityType.REVIEW_TOPIC
        )

    # Twenty-five minutes over three paragraphs oversells the material.
    if topic.coverage_status in active.coverage.thin:
        return ActivityType.REVIEW_TOPIC

    return ActivityType.LEARN_NEW_TOPIC


def estimate_minutes(
    activity_type: ActivityType,
    context: TopicContext,
    policy: PlanningPolicy | None = None,
) -> int:
    """How long this should take."""
    active = policy or get_policy()
    duration = active.duration
    minutes = duration.for_activity(activity_type.value)

    # Partly known needs less time than met for the first time.
    if context.topic.mastery_state is MasteryState.STRONG:
        minutes = int(minutes * 0.6)
    elif context.topic.mastery_state is MasteryState.SECURE:
        minutes = int(minutes * 0.8)

    # Thin material supports a shorter session, because there is less of it.
    if context.topic.coverage_status in active.coverage.thin:
        minutes = int(minutes * 0.8)

    return max(duration.minimum_minutes, min(minutes, duration.maximum_minutes))


def _expected_effect(activity_type: ActivityType) -> str:
    """What the student should get out of this, in plain terms."""
    return {
        ActivityType.LEARN_NEW_TOPIC: "Covers this topic for the first time.",
        ActivityType.REVIEW_TOPIC: "Refreshes what you have already studied.",
        ActivityType.PREREQUISITE_REVIEW: (
            "Rebuilds the foundation the next topic depends on."
        ),
        ActivityType.FLASHCARD_REVIEW: "Keeps existing knowledge from fading.",
        ActivityType.KNOWLEDGE_CHECK: "Shows where your understanding stands.",
        ActivityType.TOPIC_PRACTICE: "Turns understanding into something you can use.",
        ActivityType.CUMULATIVE_REVIEW: "Connects several topics before an assessment.",
        ActivityType.REVISION_ACTIVITY: "Consolidates a topic ahead of assessment.",
        ActivityType.COVERAGE_RECOVERY: (
            "Adds the material needed before this topic can be taught."
        ),
    }.get(activity_type, "")


def build_activity(
    context: TopicContext,
    breakdown: ScoreBreakdown,
    snapshot: PlanningSnapshot,
    policy: PlanningPolicy | None = None,
) -> PlannedActivity:
    """Make one candidate activity from a scored topic."""
    active = policy or get_policy()
    activity_type = choose_activity_type(context, active)
    is_recovery = activity_type is ActivityType.COVERAGE_RECOVERY

    reason_codes = list(breakdown.reason_codes)
    if is_recovery and ReasonCode.NO_COVERAGE not in reason_codes:
        reason_codes.append(ReasonCode.NO_COVERAGE)

    # "Next new topic" is only true when the work really is first teaching.
    if activity_type is not ActivityType.LEARN_NEW_TOPIC:
        reason_codes = [
            r for r in reason_codes if r is not ReasonCode.PLANNED_NEW_TOPIC
        ]

    if not reason_codes:
        # A topic reaching here purely on sequence is still explainable.
        reason_codes.append(ReasonCode.PLANNED_NEW_TOPIC)

    return PlannedActivity(
        course_uuid=context.course.uuid,
        course_title=context.course.title,
        topic_uuid=context.topic.uuid,
        topic_title=context.topic.title,
        activity_type=activity_type,
        estimated_minutes=estimate_minutes(activity_type, context, active),
        priority=breakdown.total,
        reason_codes=reason_codes,
        expected_effect=_expected_effect(activity_type),
        dependency_context=dependency_context(context),
        assessment_context=assessment_context(context),
        coverage_context=coverage_context(context),
        is_coverage_recovery=is_recovery,
        policy_version=active.version,
    )


def generate_candidates(
    snapshot: PlanningSnapshot,
    today,
    policy: PlanningPolicy | None = None,
) -> list[PlannedActivity]:
    """Every activity worth considering today, best first."""
    from app.planning.scoring import build_contexts, score_topic

    active = policy or get_policy()
    excluded = (
        set(snapshot.override.exclude_course_uuids) if snapshot.override else set()
    )

    candidates: list[PlannedActivity] = []
    blocked_out = 0
    for course in snapshot.active_courses:
        if course.uuid in excluded:
            continue

        contexts = build_contexts(course, today, active)
        for context in contexts.values():
            # Its unmet prerequisite is a candidate here too and is studied first.
            # Offering both puts the advanced topic ahead of what it depends on.
            if context.is_blocked:
                blocked_out += 1
                continue

            breakdown = score_topic(context, snapshot, today, active)
            if breakdown.total <= 0:
                continue
            candidates.append(build_activity(context, breakdown, snapshot, active))

    logger.info(
        "planning.candidates_generated",
        courses=len(snapshot.active_courses),
        candidates=len(candidates),
        held_back_by_prerequisites=blocked_out,
    )
    return sorted(candidates, key=lambda a: a.priority, reverse=True)
