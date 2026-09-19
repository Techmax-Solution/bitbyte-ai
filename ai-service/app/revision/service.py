"""Putting exam preparation together.

The entry points the API calls, and the place the boundary is kept:

    **Phase 9 says what kind of work the evidence suggests.
    Phase 4 says what fits in the time the student has.**

Nothing here builds a schedule, orders a day, or decides between courses. A
student with exams in two subjects three days apart has one evening, and only
the planner - which knows their availability, their other commitments and what
they missed last week - can divide it. Phase 9 produces a risk picture per
course and stops.

`estimated_minutes` exists for exactly one purpose: to notice when the work
suggested exceeds the time available and say so, rather than handing Phase 4 six
hours of work for a ninety-minute evening and letting it discover the problem.
That is `capacity_shortfall`, and it is a fact to report, not a plan to trim.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from uuid import UUID

import structlog
from pydantic import BaseModel, Field

from app.mastery.schemas import (
    AdaptationSignal,
    MasteryState,
    SignalType,
    TopicMasterySnapshot,
)
from app.revision import blueprint as blueprint_module
from app.revision import priority
from app.revision.horizon import allows_new_learning, horizon_for, is_actionable
from app.revision.policy import RevisionPolicyConfig, get_policy
from app.revision.readiness import estimate as estimate_readiness
from app.revision.schemas import (
    ExamHorizon,
    ExamReadinessSnapshot,
    MockResult,
    PreparationPlan,
    ReadinessState,
    RevisionPolicy,
    RevisionStage,
    TopicRisk,
)

logger = structlog.get_logger(__name__)


class CourseExamContext(BaseModel):
    """What Laravel knows about a course and its assessment.

    Sent rather than looked up, like every other phase: the confirmed map and
    the assessment dates are Laravel's, and preparation built on this service's
    own idea of them would ignore every edit the student made.
    """

    course_uuid: UUID
    course_title: str = ""
    topic_uuids: list[UUID] = Field(default_factory=list)
    topic_titles: dict[UUID, str] = Field(default_factory=dict)
    coverage_by_topic: dict[UUID, str] = Field(default_factory=dict)
    prerequisite_counts: dict[UUID, int] = Field(default_factory=dict)

    assessment_uuid: UUID | None = None
    assessment_title: str = ""
    assessment_date: date | None = None
    assessment_weight: float | None = None
    # True when the assessment has been cancelled or archived. Preparation stops;
    # the history stays.
    assessment_archived: bool = False

    timezone: str | None = None
    student_initiated_revision: bool = False
    available_minutes: int | None = None
    course_map_version: int = 0
    source_snapshot: str = ""


def _signals_for(
    risks: Sequence[TopicRisk],
    horizon: ExamHorizon,
    allow_new_learning: bool,
    policy: RevisionPolicyConfig,
) -> list[AdaptationSignal]:
    """What the risk picture suggests, as signals Phase 4 already understands."""
    signals: list[AdaptationSignal] = []
    final = horizon.stage is RevisionStage.FINAL_PREPARATION

    for risk in risks:
        if risk.coverage_blocked:
            # Nothing can be practised into existence. This outranks everything
            # else on the topic, so nothing further is emitted for it.
            signals.append(AdaptationSignal(
                signal_type=SignalType.SOURCE_COVERAGE_BLOCK,
                topic_uuid=risk.topic_uuid,
                urgency=0.9,
                note="no usable material teaches this topic",
            ))
            continue

        if risk.never_assessed:
            # Never asked about. Wants evidence, not remediation - re-teaching
            # would waste the time of somebody who may already know it.
            signals.append(AdaptationSignal(
                signal_type=(
                    SignalType.NEEDS_MORE_EVIDENCE if not allow_new_learning
                    else SignalType.TEACH_FOUNDATION
                ),
                topic_uuid=risk.topic_uuid,
                urgency=round(min(0.85, 0.45 + risk.score / 2), 4),
                note=(
                    "has not been assessed yet"
                    if not allow_new_learning
                    else "confirmed in scope and not yet taught"
                ),
            ))
            continue

        if risk.unresolved_misconceptions:
            signals.append(AdaptationSignal(
                signal_type=SignalType.MISCONCEPTION_REPAIR,
                topic_uuid=risk.topic_uuid,
                misconception_codes=list(risk.unresolved_misconceptions),
                urgency=round(min(0.95, 0.7 + risk.score / 4), 4),
            ))

        if risk.is_high_risk:
            signals.append(AdaptationSignal(
                signal_type=(
                    SignalType.PROTECT_TOPIC if final else SignalType.TARGETED_PRACTICE
                ),
                topic_uuid=risk.topic_uuid,
                urgency=round(min(0.95, risk.score), 4),
                note="highest-value use of the remaining time" if final else "",
            ))
        elif risk.mastery_state in {MasteryState.SECURE, MasteryState.STRONG}:
            # Well evidenced: less work, never none. Secure and Strong are
            # statements about now, and both decay without retrieval.
            signals.append(AdaptationSignal(
                signal_type=SignalType.LIGHT_REVIEW,
                topic_uuid=risk.topic_uuid,
                urgency=0.25,
            ))

        if risk.days_since_retrieval is not None and (
            risk.days_since_retrieval >= policy.risk.retrieval_overdue_days
        ):
            signals.append(AdaptationSignal(
                signal_type=SignalType.SCHEDULE_DELAYED_RETRIEVAL,
                topic_uuid=risk.topic_uuid,
                urgency=0.55,
                note=f"last worked on {int(risk.days_since_retrieval)} days ago",
            ))

    # Course-level signals need a topic to hang on. A blocked one would break
    # the rule that a block is the only signal its topic carries.
    anchor = next(
        (r.topic_uuid for r in risks if not r.coverage_blocked),
        risks[0].topic_uuid if risks else UUID(int=0),
    )

    cumulative = priority.cumulative_targets(risks)
    if len(cumulative) >= 2 and horizon.stage is not RevisionStage.NORMAL:
        signals.append(AdaptationSignal(
            signal_type=SignalType.MIXED_PRACTICE,
            topic_uuid=cumulative[0],
            subskills=[],
            urgency=0.6,
            note="mixed practice across topics the student has been taught",
        ))

    if final:
        signals.append(AdaptationSignal(
            signal_type=SignalType.TIMED_PRACTICE,
            topic_uuid=anchor,
            urgency=0.5,
            note="practice under exam conditions",
        ))

    signals.sort(key=lambda s: s.urgency, reverse=True)
    return signals


def _estimate_minutes(
    signals: Sequence[AdaptationSignal], policy: RevisionPolicyConfig
) -> int:
    """Roughly what the suggested work would cost.

    An estimate, so a shortfall can be noticed. Not a schedule, and not a claim
    about how long anything takes for a particular person.
    """
    costs = policy.preparation
    per_type = {
        SignalType.TARGETED_PRACTICE: costs.minutes_per_targeted_practice,
        SignalType.PROTECT_TOPIC: costs.minutes_per_targeted_practice,
        SignalType.TEACH_FOUNDATION: costs.minutes_per_targeted_practice,
        SignalType.MISCONCEPTION_REPAIR: costs.minutes_per_misconception_repair,
        SignalType.MIXED_PRACTICE: costs.minutes_per_cumulative_quiz,
        SignalType.CUMULATIVE_REVIEW: costs.minutes_per_cumulative_quiz,
        SignalType.SCHEDULE_DELAYED_RETRIEVAL: costs.minutes_per_flashcard_review,
        SignalType.LIGHT_REVIEW: costs.minutes_per_light_review,
        SignalType.REVISION_NOTE: costs.minutes_per_revision_note,
        SignalType.NEEDS_MORE_EVIDENCE: costs.minutes_per_targeted_practice,
        SignalType.TIMED_PRACTICE: costs.minutes_per_cumulative_quiz,
        SignalType.MOCK_EXAM: costs.minutes_per_mock,
    }
    return sum(per_type.get(s.signal_type, 0) for s in signals)


def revision_policy(
    context: CourseExamContext,
    snapshots: Sequence[TopicMasterySnapshot],
    mocks: Sequence[MockResult] = (),
    now: datetime | None = None,
    policy: RevisionPolicyConfig | None = None,
) -> RevisionPolicy:
    """What kind of preparation this course needs, for Phase 4 to act on."""
    active = policy or get_policy()
    moment = now or datetime.now(UTC)

    horizon = horizon_for(
        assessment_uuid=context.assessment_uuid,
        title=context.assessment_title,
        on_date=None if context.assessment_archived else context.assessment_date,
        weight=context.assessment_weight,
        timezone=context.timezone,
        now=moment,
        student_initiated=context.student_initiated_revision,
        policy=active,
    )

    if not is_actionable(horizon):
        # The assessment has happened. No further preparation is produced for
        # it, and nothing already recorded is touched.
        logger.info(
            "revision.assessment_past",
            course_uuid=str(context.course_uuid),
            days_remaining=horizon.days_remaining,
        )
        return RevisionPolicy(
            course_uuid=context.course_uuid,
            student_uuid=snapshots[0].student_uuid if snapshots else UUID(int=0),
            horizon=horizon,
            stage=RevisionStage.PAST,
            policy_version=active.readiness_policy_version,
        )

    mock_scores = {
        t.topic_uuid: (t.raw_score / t.max_score if t.max_score else 0.0)
        for mock in mocks
        for t in mock.topic_performance
        if t.topic_uuid is not None
    }

    risks = priority.rank(
        snapshots,
        horizon,
        moment,
        coverage_by_topic=context.coverage_by_topic,
        prerequisite_counts=context.prerequisite_counts,
        mock_scores=mock_scores,
        policy=active,
    )

    new_learning = allows_new_learning(horizon, active)
    signals = _signals_for(risks, horizon, new_learning, active)
    eligibility = blueprint_module.assess_eligibility(
        context.topic_uuids, context.coverage_by_topic, active
    )

    if eligibility.eligible and horizon.stage is not RevisionStage.NORMAL:
        signals.append(AdaptationSignal(
            signal_type=SignalType.MOCK_EXAM,
            topic_uuid=next(
                (r.topic_uuid for r in risks if not r.coverage_blocked),
                risks[0].topic_uuid if risks else UUID(int=0),
            ),
            urgency=0.65,
            note="a mock would add exam-like evidence",
        ))

    return RevisionPolicy(
        course_uuid=context.course_uuid,
        student_uuid=snapshots[0].student_uuid if snapshots else UUID(int=0),
        horizon=horizon,
        stage=horizon.stage,
        student_initiated=context.student_initiated_revision,
        high_risk_topics=priority.high_risk(risks, active),
        strong_topics=priority.strong(risks),
        retrieval_targets=priority.retrieval_targets(risks, active),
        cumulative_practice_targets=priority.cumulative_targets(risks),
        coverage_blocks=priority.coverage_blocked(risks),
        first_time_coverage=[
            r.topic_uuid for r in risks
            if r.never_assessed and not r.coverage_blocked and new_learning
        ],
        mock_eligible=eligibility.eligible,
        mock_ineligible_reason=eligibility.reason if not eligibility.eligible else "",
        signals=signals,
        policy_version=active.readiness_policy_version,
    )


def preparation_plan(
    revision: RevisionPolicy,
    available_minutes: int | None = None,
    policy: RevisionPolicyConfig | None = None,
) -> PreparationPlan:
    """What the suggested work costs, and whether it fits.

    Where a cram plan is refused. An exam tomorrow and five hours of high-value
    work against ninety minutes is a real situation, and the honest response is
    to say the time does not cover it and let the planner protect the most
    valuable part - not to produce a five-hour evening nobody will complete.
    """
    active = policy or get_policy()
    estimated = _estimate_minutes(revision.signals, active)
    shortfall = (
        available_minutes is not None and estimated > available_minutes
    )

    note = ""
    if shortfall:
        note = (
            f"The suggested work is about {estimated} minutes against "
            f"{available_minutes} available. The highest-risk topics are listed "
            "first so the plan can protect them."
        )

    if shortfall:
        logger.info(
            "revision.capacity_shortfall",
            course_uuid=str(revision.course_uuid),
            estimated_minutes=estimated,
            available_minutes=available_minutes,
            signals=len(revision.signals),
        )

    return PreparationPlan(
        course_uuid=revision.course_uuid,
        student_uuid=revision.student_uuid,
        stage=revision.stage,
        horizon=revision.horizon,
        signals=list(revision.signals),
        estimated_minutes=estimated,
        available_minutes=available_minutes,
        capacity_shortfall=shortfall,
        note=note,
    )


def readiness(
    context: CourseExamContext,
    snapshots: Sequence[TopicMasterySnapshot],
    mocks: Sequence[MockResult] = (),
    previous: ExamReadinessSnapshot | None = None,
    now: datetime | None = None,
    policy: RevisionPolicyConfig | None = None,
) -> ExamReadinessSnapshot:
    """How prepared the evidence says the student is for this course."""
    active = policy or get_policy()
    moment = now or datetime.now(UTC)

    horizon = horizon_for(
        assessment_uuid=context.assessment_uuid,
        title=context.assessment_title,
        on_date=None if context.assessment_archived else context.assessment_date,
        weight=context.assessment_weight,
        timezone=context.timezone,
        now=moment,
        student_initiated=context.student_initiated_revision,
        policy=active,
    )

    mock_scores = {
        t.topic_uuid: (t.raw_score / t.max_score if t.max_score else 0.0)
        for mock in mocks
        for t in mock.topic_performance
        if t.topic_uuid is not None
    }
    risks = priority.rank(
        snapshots,
        horizon,
        moment,
        coverage_by_topic=context.coverage_by_topic,
        prerequisite_counts=context.prerequisite_counts,
        mock_scores=mock_scores,
        policy=active,
    )

    return estimate_readiness(
        student_uuid=snapshots[0].student_uuid if snapshots else UUID(int=0),
        course_uuid=context.course_uuid,
        topic_uuids=context.topic_uuids,
        snapshots=snapshots,
        coverage_by_topic=context.coverage_by_topic,
        mocks=mocks,
        risks=risks,
        horizon=horizon,
        course_title=context.course_title,
        previous_state=(
            previous.state if previous else ReadinessState.NOT_ENOUGH_EVIDENCE
        ),
        now=moment,
        policy=active,
    )
