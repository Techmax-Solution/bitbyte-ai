"""Recomputing mastery, and keeping the answer the same however it is reached.

The one property this module exists to guarantee:

    **An incremental update and a full rebuild must produce the same snapshot.**

Both paths run the same calculation over the same evidence. That sounds
trivially true and is easy to lose: the tempting optimisation is to fold new
evidence into an existing score without revisiting the old, and it breaks
immediately, because recency weighting means yesterday's evidence is worth
something different today. A model where "add one answer" and "recompute
everything" disagree is one where a student's estimate depends on the order
their queue happened to drain.

So `recalculate` always computes from the whole evidence set. What "incremental"
buys is not skipping work but skipping *re-fetching*: the caller passes the
evidence it already has plus whatever is new, and deduplication handles the
overlap.

Everything here is a pure function of its inputs. Nothing is persisted; Laravel
holds the evidence and the snapshots. That is what makes a rebuild safe to run
at any time and what keeps there being one system of record.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime
from uuid import UUID

import structlog
from pydantic import BaseModel, Field

from app.mastery import adaptation, transitions
from app.mastery.engine import estimate
from app.mastery.normalize import normalize_all
from app.mastery.policy import MasteryPolicy, get_policy
from app.mastery.schemas import (
    AdaptationSignal,
    Confidence,
    CourseMasterySummary,
    MasteryChangeEvent,
    MasteryExplanation,
    MasteryState,
    TopicMasterySnapshot,
)
from app.mastery.signals import utcnow
from app.tutor.schemas import EvidenceEventProposal

logger = structlog.get_logger(__name__)


class TopicContext(BaseModel):
    """What Laravel knows about a topic that the evidence cannot say.

    The course map's structure, the previous snapshot, and whether the material
    covers the topic at all. Sent rather than looked up, for the same reason
    every other phase does it: the confirmed map is Laravel's, and a mastery
    estimate built on this service's own idea of the topic would ignore every
    edit the student made.
    """

    topic_uuid: UUID
    title: str = ""
    course_uuid: UUID | None = None
    subskills: list[str] = Field(default_factory=list)
    # What the map listed when the previous snapshot was computed. The
    # difference is how scope expansion is detected.
    previous_subskills: list[str] = Field(default_factory=list)
    source_coverage_status: str = "adequate"
    prerequisite_topic_uuids: list[UUID] = Field(default_factory=list)
    prerequisite_evidence: dict[str, str] = Field(default_factory=dict)
    previous_snapshot: TopicMasterySnapshot | None = None


class RecalculationResult(BaseModel):
    """Everything one recomputation produced."""

    snapshot: TopicMasterySnapshot
    change: MasteryChangeEvent | None = None
    explanation: MasteryExplanation | None = None
    signals: list[AdaptationSignal] = Field(default_factory=list)
    planner_feedback: dict = Field(default_factory=dict)
    replan_recommended: bool = False


def recalculate(
    events: Iterable[EvidenceEventProposal],
    context: TopicContext,
    student_uuid: UUID,
    now: datetime | None = None,
    prerequisites: dict[UUID, TopicMasterySnapshot] | None = None,
    policy: MasteryPolicy | None = None,
) -> RecalculationResult:
    """Recompute one topic from its evidence.

    `events` is every event for this topic, not only the new ones. Passing only
    the new ones would produce a different answer from a rebuild, because the
    weight of old evidence changes as it ages.
    """
    active = policy or get_policy()
    moment = now or utcnow()
    previous = context.previous_snapshot

    evidence = normalize_all(events)

    snapshot = estimate(
        evidence,
        topic_uuid=context.topic_uuid,
        student_uuid=student_uuid,
        course_uuid=context.course_uuid,
        topic_title=context.title,
        expected_subskills=context.subskills,
        previously_expected_subskills=context.previous_subskills,
        previous_state=(
            previous.state if previous else MasteryState.NOT_ENOUGH_EVIDENCE
        ),
        now=moment,
        policy=active,
    )

    change = transitions.change_event(previous, snapshot, moment, active)
    signals = adaptation.for_topic(
        snapshot,
        now=moment,
        prerequisites=prerequisites,
        prerequisite_evidence={
            UUID(key): value
            for key, value in context.prerequisite_evidence.items()
        },
        source_coverage_status=context.source_coverage_status,
        policy=active,
    )

    return RecalculationResult(
        snapshot=snapshot,
        change=change,
        explanation=transitions.explain(snapshot, previous),
        signals=signals,
        planner_feedback=adaptation.planner_feedback(snapshot, signals),
        replan_recommended=(
            adaptation.should_replan([change]) if change else False
        ),
    )


def rebuild(
    events_by_topic: dict[UUID, list[EvidenceEventProposal]],
    contexts: Sequence[TopicContext],
    student_uuid: UUID,
    now: datetime | None = None,
    policy: MasteryPolicy | None = None,
) -> list[RecalculationResult]:
    """Recompute every topic from evidence history.

    The safe path after an algorithm change, a bug fix, a question
    invalidation or a migration. Runs the same calculation as an incremental
    update, so a rebuild can be used to check one: if they disagree, the
    incremental path is wrong.

    Prerequisite snapshots are resolved in two passes, because a topic's
    prerequisite signal depends on its prerequisites' estimates and those are
    being computed in the same run. Computing them once and then reading them is
    simpler and more predictable than trying to order the topics.
    """
    active = policy or get_policy()
    moment = now or utcnow()

    first_pass: dict[UUID, TopicMasterySnapshot] = {}
    for context in contexts:
        evidence = normalize_all(events_by_topic.get(context.topic_uuid, []))
        first_pass[context.topic_uuid] = estimate(
            evidence,
            topic_uuid=context.topic_uuid,
            student_uuid=student_uuid,
            course_uuid=context.course_uuid,
            topic_title=context.title,
            expected_subskills=context.subskills,
            previously_expected_subskills=context.previous_subskills,
            previous_state=(
                context.previous_snapshot.state
                if context.previous_snapshot
                else MasteryState.NOT_ENOUGH_EVIDENCE
            ),
            now=moment,
            policy=active,
        )

    results: list[RecalculationResult] = []
    for context in contexts:
        prerequisites = {
            uuid: first_pass[uuid]
            for uuid in context.prerequisite_topic_uuids
            if uuid in first_pass
        }
        results.append(
            recalculate(
                events_by_topic.get(context.topic_uuid, []),
                context,
                student_uuid,
                now=moment,
                prerequisites=prerequisites,
                policy=active,
            )
        )

    logger.info(
        "mastery.rebuilt",
        student_uuid=str(student_uuid),
        topics=len(contexts),
        changed=sum(1 for result in results if result.change is not None),
        policy_version=active.mastery_policy_version,
    )
    return results


def course_summary(
    snapshots: Sequence[TopicMasterySnapshot],
    course_uuid: UUID,
    course_title: str = "",
    policy: MasteryPolicy | None = None,
) -> CourseMasterySummary:
    """How a course stands, as counts rather than as a number.

    Deliberately not an average of topic scores. Averaging lets two well-known
    topics hide four nobody has been asked about, and produces something that
    looks like a grade while describing nothing in particular - which is exactly
    what this model is not allowed to be.

    The honest headline is `evidence_coverage`: the share of topics there is
    enough evidence to say anything about. It describes how much is known rather
    than implying how good the student is.
    """
    active = policy or get_policy()
    counts = dict.fromkeys(MasteryState, 0)
    needs_attention: list[UUID] = []
    without_evidence: list[UUID] = []
    misconceptions = 0
    confidences: list[Confidence] = []

    for snapshot in snapshots:
        counts[snapshot.state] += 1
        misconceptions += len(snapshot.unresolved_misconceptions)
        confidences.append(snapshot.confidence)

        if snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE:
            without_evidence.append(snapshot.topic_uuid)
        elif snapshot.state in {MasteryState.EMERGING, MasteryState.DEVELOPING}:
            needs_attention.append(snapshot.topic_uuid)
        elif snapshot.unresolved_misconceptions:
            needs_attention.append(snapshot.topic_uuid)

    total = len(snapshots)
    evidenced = total - counts[MasteryState.NOT_ENOUGH_EVIDENCE]

    # The course's confidence is the weakest link rather than the mean: a course
    # is only as well understood as the parts nobody has checked.
    if not confidences or not evidenced:
        overall = Confidence.LOW
    else:
        ranked = sorted(confidences, key=lambda c: c.rank)
        overall = ranked[len(ranked) // 4]

    summary = CourseMasterySummary(
        course_uuid=course_uuid,
        course_title=course_title,
        not_enough_evidence_count=counts[MasteryState.NOT_ENOUGH_EVIDENCE],
        emerging_count=counts[MasteryState.EMERGING],
        developing_count=counts[MasteryState.DEVELOPING],
        secure_count=counts[MasteryState.SECURE],
        strong_count=counts[MasteryState.STRONG],
        topics_needing_attention=needs_attention,
        topics_without_evidence=without_evidence,
        unresolved_misconception_count=misconceptions,
        overall_confidence=overall,
        evidence_coverage=round(evidenced / total, 4) if total else 0.0,
        mastery_policy_version=active.mastery_policy_version,
    )

    logger.info(
        "mastery.course_summary",
        course_uuid=str(course_uuid),
        topics=total,
        evidenced=evidenced,
        needing_attention=len(needs_attention),
    )
    return summary
