"""Candidate activities.

Turning "this topic matters" into "here is something to do about it".

The decision that carries the most weight is the first one: a topic in the
course but with no material teaching it does **not** become a lesson. Phases 1
to 3 exist to stop the service asserting things no document supports, and
scheduling an AI lesson for a topic whose coverage is `missing` would undo all
of it at the last step — the student would receive generated content with no
source behind it, in the one place they are least equipped to notice.

So that case produces a coverage recovery action: add material for this topic.
It costs the student a couple of minutes, it is never counted as study time,
and it is marked so nothing downstream mistakes it for learning. "We cannot
teach this yet" is a useful thing to say. Pretending otherwise is not.

Everything else follows from what the student's state actually is: unmet
prerequisites send them back before forward, due retrieval outranks first
teaching, thin coverage is offered as review rather than as a full lesson.
"""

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

# Mastery states where the topic has been met before, so review is the right
# shape of work rather than first teaching.
_ALREADY_MET = {
    MasteryState.DEVELOPING,
    MasteryState.SECURE,
    MasteryState.STRONG,
}


def choose_activity_type(
    context: TopicContext, policy: PlanningPolicy | None = None
) -> ActivityType:
    """What kind of work this topic needs next.

    Ordered by what would be wasted by getting it wrong. Teaching from material
    that does not exist is the worst outcome, so it is checked first; teaching
    something whose foundation is missing is next; after that the choice is
    between revisiting and first learning, where a wrong guess costs a
    mismatched session rather than a false claim.
    """
    active = policy or get_policy()
    topic = context.topic

    # No material can teach this. The next useful action is to add some.
    if not active.coverage.is_teachable(topic.coverage_status):
        return ActivityType.COVERAGE_RECOVERY

    # Due review comes before new ground. Knowledge already built is cheap to
    # keep and expensive to rebuild.
    if topic.retrieval_due:
        return (
            ActivityType.FLASHCARD_REVIEW
            if topic.mastery_state in {MasteryState.SECURE, MasteryState.STRONG}
            else ActivityType.REVIEW_TOPIC
        )

    # Shoring up a foundation others depend on. Distinct from first teaching:
    # the student has met this before and what it holds up needs it solid.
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

    # Thin but usable material supports a review, not a full lesson. Offering
    # twenty-five minutes of teaching over three paragraphs wastes the time and
    # tells the student the material is better than it is.
    if topic.coverage_status in active.coverage.thin:
        return ActivityType.REVIEW_TOPIC

    return ActivityType.LEARN_NEW_TOPIC


def estimate_minutes(
    activity_type: ActivityType,
    context: TopicContext,
    policy: PlanningPolicy | None = None,
) -> int:
    """How long this should take.

    A policy default adjusted for what is known about the student and the
    topic. Kept as a function rather than a constant so that real completion
    data can calibrate it later without changing anything that calls it.
    """
    active = policy or get_policy()
    duration = active.duration
    minutes = duration.for_activity(activity_type.value)

    # A topic already partly known needs less time than one met for the first
    # time.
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

    # The sequence signal fires on any unlearned topic, but "next new topic" is
    # only true when the work really is first teaching. Leaving it on a review
    # or on a request for material describes the activity wrongly to the
    # student, which is the one thing reason codes cannot afford to do.
    if activity_type is not ActivityType.LEARN_NEW_TOPIC:
        reason_codes = [
            r for r in reason_codes if r is not ReasonCode.PLANNED_NEW_TOPIC
        ]

    if not reason_codes:
        # Every selected activity must carry at least one reason. A topic that
        # reached this point purely on sequence is still explainable, and
        # saying so is better than returning an unexplained recommendation.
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
    """Every activity worth considering today, best first.

    Archived and paused courses are excluded here rather than filtered later,
    so nothing downstream has to remember to. Excluded courses named by the
    student are dropped for the same reason.
    """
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
            # A topic whose foundation is missing is not offered today. Its
            # unmet prerequisite is a candidate in this same course and carries
            # a bonus for what it blocks, so it gets studied first and this
            # topic returns once it is no longer blocked.
            #
            # Offering both would put the advanced topic in tonight's session
            # ahead of the thing it depends on, which is precisely the evening
            # of confusion the dependency graph exists to prevent.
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
