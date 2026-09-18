"""Course roadmaps.

The learning sequence inside one course: what to study, in what order, and
roughly when — but never at what time.

A roadmap is not a calendar. Scheduling a semester minute by minute produces a
plan that is wrong on the first day and unrevisable on the second, because
every later entry depends on the student having done the earlier ones exactly
when predicted. So a roadmap holds sequence, priority and a recommended window,
and the mission decides what actually happens tonight.

The recommended window is a range rather than a date for the same reason. "Some
time in the next fortnight, and before the exam" is both honest and useful;
"Thursday at 18:20" is neither.

Confidence falls when the course map is unconfirmed. A roadmap over an
unverified AI proposal is still worth having — a student who has not yet
reviewed their map should not be left with nothing — but it must not be
presented with the authority of one they checked.
"""

from __future__ import annotations

from datetime import date, timedelta
from uuid import UUID

import structlog

from app.planning.activities import choose_activity_type, estimate_minutes
from app.planning.policy import PlanningPolicy, get_policy
from app.planning.schemas import (
    ActivityType,
    CourseRoadmap,
    CourseSnapshot,
    PlanningSnapshot,
    RoadmapItem,
)
from app.planning.scoring import (
    assessment_context,
    build_contexts,
    coverage_context,
    dependency_context,
    score_topic,
)

logger = structlog.get_logger(__name__)

# How much a roadmap can be trusted, by what it was built from.
CONFIRMED_CONFIDENCE = 0.9
UNCONFIRMED_CONFIDENCE = 0.45

# How far ahead a topic with no deadline is recommended for.
DEFAULT_HORIZON_DAYS = 21


def _sequence_topics(course: CourseSnapshot) -> list[UUID]:
    """Order topics so prerequisites come before what depends on them.

    A depth-first walk over the prerequisite graph, falling back to the course
    map's own sequence. Phase 3 already rejected cycles, but this runs over
    data Laravel owns and may have edited, so a cycle is tolerated here rather
    than raised: a topic already being visited is skipped, which degrades the
    order without losing the topic.
    """
    by_uuid = {topic.uuid: topic for topic in course.topics}
    ordered: list[UUID] = []
    visiting: set[UUID] = set()
    placed: set[UUID] = set()

    def visit(uuid: UUID) -> None:
        if uuid in placed or uuid in visiting:
            return
        visiting.add(uuid)
        topic = by_uuid.get(uuid)
        if topic is not None:
            for prerequisite in topic.prerequisite_topic_uuids:
                if prerequisite in by_uuid:
                    visit(prerequisite)
        visiting.discard(uuid)
        placed.add(uuid)
        ordered.append(uuid)

    for topic in sorted(course.topics, key=lambda t: t.sequence):
        visit(topic.uuid)

    return ordered


def _window(
    days_to_assessment: int | None,
    position: int,
    total: int,
    today: date,
) -> tuple[date, date]:
    """When a topic should be studied, as a range.

    Work is spread across the time before the assessment in course order, so
    early topics are recommended early and later ones later. The range is
    deliberately wide: the point is to say "this comes before that, and all of
    it before the exam", not to book an evening.
    """
    if days_to_assessment is None or days_to_assessment <= 0:
        horizon = DEFAULT_HORIZON_DAYS
    else:
        horizon = days_to_assessment

    span = max(total, 1)
    start_offset = int(horizon * position / span)
    end_offset = max(start_offset + 1, int(horizon * (position + 1) / span))

    return today + timedelta(days=start_offset), today + timedelta(days=end_offset)


def build_roadmap(
    course: CourseSnapshot,
    snapshot: PlanningSnapshot,
    today: date,
    policy: PlanningPolicy | None = None,
) -> CourseRoadmap:
    """The learning sequence for one course."""
    active = policy or get_policy()
    contexts = build_contexts(course, today, active)
    order = _sequence_topics(course)

    items: list[RoadmapItem] = []
    blocked = 0

    for position, topic_uuid in enumerate(order):
        context = contexts.get(topic_uuid)
        if context is None:
            continue

        topic = context.topic
        if topic.is_completed and not topic.retrieval_due:
            continue

        activity_type = choose_activity_type(context, active)
        breakdown = score_topic(context, snapshot, today, active)
        earliest, latest = _window(
            context.days_to_assessment, position, len(order), today
        )

        # Blocked means the work cannot usefully be done yet, for two quite
        # different reasons: no material exists to teach it, or its foundation
        # is missing. Both are reported so the roadmap explains itself rather
        # than silently reordering.
        is_blocked = not context.is_teachable or context.is_blocked
        if is_blocked:
            blocked += 1

        items.append(
            RoadmapItem(
                course_uuid=course.uuid,
                topic_uuid=topic.uuid,
                topic_title=topic.title,
                activity_type=activity_type,
                priority=breakdown.total,
                sequence=position,
                estimated_minutes=estimate_minutes(activity_type, context, active),
                earliest_recommended_date=earliest,
                latest_recommended_date=latest,
                reason_codes=list(breakdown.reason_codes),
                dependency_context=dependency_context(context),
                coverage_context=coverage_context(context),
                assessment_context=assessment_context(context),
                is_blocked=is_blocked,
                blocked_reason=(
                    "No material covers this topic yet."
                    if not context.is_teachable
                    else (
                        "An earlier topic needs to be studied first."
                        if context.is_blocked
                        else ""
                    )
                ),
            )
        )

    warnings: list[str] = []
    if not course.map_confirmed:
        warnings.append(
            "unconfirmed_course_map: this roadmap is built from a proposal the "
            "student has not reviewed"
        )
    if not course.topics:
        warnings.append("no_topics: this course has no confirmed topics yet")

    return CourseRoadmap(
        course_uuid=course.uuid,
        course_title=course.title,
        map_confirmed=course.map_confirmed,
        confidence=(
            CONFIRMED_CONFIDENCE if course.map_confirmed else UNCONFIRMED_CONFIDENCE
        ),
        items=items,
        total_estimated_minutes=sum(
            item.estimated_minutes
            for item in items
            if item.activity_type is not ActivityType.COVERAGE_RECOVERY
        ),
        blocked_item_count=blocked,
        warnings=warnings,
    )


def build_roadmaps(
    snapshot: PlanningSnapshot,
    today: date,
    policy: PlanningPolicy | None = None,
) -> list[CourseRoadmap]:
    """A roadmap per active course.

    Archived and paused courses are excluded: a roadmap implies work to come,
    and offering one for a course the student has put down is noise.
    """
    roadmaps = [
        build_roadmap(course, snapshot, today, policy)
        for course in snapshot.active_courses
    ]

    logger.info(
        "planning.roadmaps_built",
        courses=len(roadmaps),
        unconfirmed=sum(1 for r in roadmaps if not r.map_confirmed),
        blocked_items=sum(r.blocked_item_count for r in roadmaps),
    )
    return roadmaps
