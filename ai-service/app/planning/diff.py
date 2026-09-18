"""What changed between two plans.

A student who confirmed a plan and then uploaded a file, or moved an exam date,
wants to know what moved — not to re-read forty roadmap entries looking for the
difference.

Every change carries the reason it happened, drawn from the same structured
vocabulary the planner uses internally. "Your plan changed" is not an
explanation; "SQL Joins moved earlier because the exam date moved from 30 days
away to 10" is, and it is also checkable.

Changes are computed by topic rather than by position. A topic that stayed put
while five others moved around it has not changed, and reporting it as changed
because its index shifted would bury the two differences that matter.
"""

from __future__ import annotations

from uuid import UUID

import structlog

from app.planning.schemas import (
    CourseRoadmap,
    PlanChange,
    PlanChangeReason,
    RoadmapItem,
    StudentPlan,
)

logger = structlog.get_logger(__name__)

# Below this, a shift in a topic's recommended timing is noise rather than news.
SIGNIFICANT_DAYS = 2


def _items_by_topic(roadmaps: list[CourseRoadmap]) -> dict[UUID, RoadmapItem]:
    return {item.topic_uuid: item for roadmap in roadmaps for item in roadmap.items}


def _timing_change(before: RoadmapItem, after: RoadmapItem) -> PlanChange | None:
    """Whether a topic's recommended window moved enough to mention."""
    if (
        before.earliest_recommended_date is None
        or after.earliest_recommended_date is None
    ):
        return None

    shift = (after.earliest_recommended_date - before.earliest_recommended_date).days
    if abs(shift) < SIGNIFICANT_DAYS:
        return None

    # The reason is taken from what the new plan says about the topic, so the
    # explanation names a cause rather than merely restating the movement.
    reason = PlanChangeReason.PREREQUISITE_RISK
    if after.assessment_context and before.assessment_context:
        if after.assessment_context.on_date != before.assessment_context.on_date:
            reason = PlanChangeReason.ASSESSMENT_DATE_CHANGED
    if after.coverage_context and before.coverage_context:
        if after.coverage_context.status != before.coverage_context.status:
            reason = PlanChangeReason.COVERAGE_GAP_DETECTED

    return PlanChange(
        reason=reason,
        course_uuid=after.course_uuid,
        topic_uuid=after.topic_uuid,
        topic_title=after.topic_title,
        before=before.earliest_recommended_date.isoformat(),
        after=after.earliest_recommended_date.isoformat(),
        detail=(
            f"Moved {abs(shift)} day(s) " + ("earlier." if shift < 0 else "later.")
        ),
    )


def diff_plans(previous: StudentPlan, current: StudentPlan) -> list[PlanChange]:
    """Every difference worth telling the student about."""
    before = _items_by_topic(previous.roadmaps)
    after = _items_by_topic(current.roadmaps)

    changes: list[PlanChange] = []

    for topic_uuid, item in after.items():
        existing = before.get(topic_uuid)

        if existing is None:
            # New work, usually because material arrived that makes a topic
            # teachable, or a course was added.
            changes.append(
                PlanChange(
                    reason=(
                        PlanChangeReason.NEW_MATERIAL_ADDED
                        if item.coverage_context and item.coverage_context.is_teachable
                        else PlanChangeReason.COURSE_ADDED
                    ),
                    course_uuid=item.course_uuid,
                    topic_uuid=topic_uuid,
                    topic_title=item.topic_title,
                    after=item.topic_title,
                    detail="Added to your plan.",
                )
            )
            continue

        # A moved assessment is reported from the date itself, not inferred
        # from the recommended window shifting. With few topics the window can
        # start today whatever the deadline, and an exam jumping from forty
        # days away to seven would otherwise go unmentioned — which is exactly
        # the change a student most needs to hear about.
        before_date = (
            existing.assessment_context.on_date if existing.assessment_context else None
        )
        after_date = (
            item.assessment_context.on_date if item.assessment_context else None
        )
        if before_date != after_date:
            changes.append(
                PlanChange(
                    reason=PlanChangeReason.ASSESSMENT_DATE_CHANGED,
                    course_uuid=item.course_uuid,
                    topic_uuid=topic_uuid,
                    topic_title=item.topic_title,
                    before=before_date.isoformat() if before_date else None,
                    after=after_date.isoformat() if after_date else None,
                    detail="The assessment date for this topic changed.",
                )
            )

        timing = _timing_change(existing, item)
        if timing is not None:
            changes.append(timing)

        if (
            existing.coverage_context
            and item.coverage_context
            and existing.coverage_context.status != item.coverage_context.status
        ):
            changes.append(
                PlanChange(
                    reason=(
                        PlanChangeReason.NEW_MATERIAL_ADDED
                        if item.coverage_context.is_teachable
                        and not existing.coverage_context.is_teachable
                        else PlanChangeReason.COVERAGE_GAP_DETECTED
                    ),
                    course_uuid=item.course_uuid,
                    topic_uuid=topic_uuid,
                    topic_title=item.topic_title,
                    before=existing.coverage_context.status,
                    after=item.coverage_context.status,
                    detail="The material available for this topic changed.",
                )
            )

        if existing.is_blocked and not item.is_blocked:
            changes.append(
                PlanChange(
                    reason=PlanChangeReason.TOPIC_COMPLETED,
                    course_uuid=item.course_uuid,
                    topic_uuid=topic_uuid,
                    topic_title=item.topic_title,
                    before="blocked",
                    after="ready",
                    detail="Its earlier topic is done, so this is ready to study.",
                )
            )

    for topic_uuid, item in before.items():
        if topic_uuid in after:
            continue
        # Gone from the plan, which normally means finished. Never reported as
        # a removal the student needs to act on.
        changes.append(
            PlanChange(
                reason=PlanChangeReason.TOPIC_COMPLETED,
                course_uuid=item.course_uuid,
                topic_uuid=topic_uuid,
                topic_title=item.topic_title,
                before=item.topic_title,
                detail="No longer scheduled.",
            )
        )

    if (
        previous.capacity.weekly_available_minutes
        != current.capacity.weekly_available_minutes
    ):
        changes.append(
            PlanChange(
                reason=PlanChangeReason.AVAILABILITY_CHANGED,
                before=f"{previous.capacity.weekly_available_minutes} minutes",
                after=f"{current.capacity.weekly_available_minutes} minutes",
                detail=("Your weekly study time changed, so the plan was rebalanced."),
            )
        )

    logger.info(
        "planning.diffed",
        previous_plan=str(previous.uuid),
        current_plan=str(current.uuid),
        changes=len(changes),
        reasons=sorted({c.reason.value for c in changes}),
    )
    return changes
