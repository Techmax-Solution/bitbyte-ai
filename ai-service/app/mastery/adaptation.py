"""What the evidence suggests should happen next."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

import structlog

from app.mastery import coverage as coverage_module
from app.mastery import misconceptions as misconception_module
from app.mastery.policy import MasteryPolicy, get_policy
from app.mastery.schemas import (
    AdaptationSignal,
    Confidence,
    MasteryState,
    ReasonCode,
    SignalType,
    TopicMasterySnapshot,
)
from app.mastery.signals import days_since, utcnow

logger = structlog.get_logger(__name__)


def _prerequisite_signal(
    snapshot: TopicMasterySnapshot,
    prerequisites: dict[UUID, TopicMasterySnapshot],
    prerequisite_evidence: dict[UUID, str],
    policy: MasteryPolicy,
) -> AdaptationSignal | None:
    """Point at a weak prerequisite rather than at the topic that exposed it."""
    rules = policy.adaptation
    weakest: tuple[float, UUID, str] | None = None

    for topic_uuid, prerequisite in prerequisites.items():
        score = prerequisite.internal_score
        if score is None or score > rules.prerequisite_weakness_ceiling:
            continue
        evidence_kind = prerequisite_evidence.get(topic_uuid, "inferred")
        weight = rules.dependency_evidence_weights.get(evidence_kind, 0.45)
        urgency = (1.0 - score) * weight
        if weakest is None or urgency > weakest[0]:
            weakest = (urgency, topic_uuid, evidence_kind)

    if weakest is None:
        return None

    urgency, target, evidence_kind = weakest
    return AdaptationSignal(
        signal_type=SignalType.PREREQUISITE_REVIEW,
        topic_uuid=snapshot.topic_uuid,
        target_topic_uuid=target,
        reason_codes=[ReasonCode.RECENT_WEAK_EVIDENCE],
        urgency=round(min(1.0, urgency), 4),
        note=(
            f"a {evidence_kind} prerequisite of this topic is also weakly "
            "evidenced"
        ),
    )


def for_topic(
    snapshot: TopicMasterySnapshot,
    now: datetime | None = None,
    prerequisites: dict[UUID, TopicMasterySnapshot] | None = None,
    prerequisite_evidence: dict[UUID, str] | None = None,
    source_coverage_status: str = "adequate",
    policy: MasteryPolicy | None = None,
) -> list[AdaptationSignal]:
    """What the evidence for one topic suggests."""
    active = policy or get_policy()
    moment = now or utcnow()
    rules = active.adaptation
    summary = snapshot.evidence_summary
    signals: list[AdaptationSignal] = []

    # Outranks everything else: the answer is more material, not more work.
    if source_coverage_status in {"missing", "insufficient", "none"}:
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.SOURCE_COVERAGE_BLOCK,
                topic_uuid=snapshot.topic_uuid,
                urgency=0.9,
                note="the uploaded material does not explain this topic",
            )
        )
        return signals

    score = snapshot.internal_score

    # Cold start: the course sequence decides, not an assumption of weakness.
    if snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE:
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.NEEDS_MORE_EVIDENCE,
                topic_uuid=snapshot.topic_uuid,
                reason_codes=[ReasonCode.NOT_ENOUGH_EVIDENCE],
                urgency=0.4,
                note="no conclusion is possible from the evidence so far",
            )
        )
        return signals

    unresolved = snapshot.unresolved_misconceptions
    repeated = misconception_module.repeated(snapshot.misconceptions)
    if repeated:
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.MISCONCEPTION_REPAIR,
                topic_uuid=snapshot.topic_uuid,
                subskills=sorted({m.subskill for m in repeated if m.subskill}),
                reason_codes=[ReasonCode.UNRESOLVED_MISCONCEPTION],
                misconception_codes=[m.code for m in repeated],
                urgency=0.85,
                note="the same misunderstanding has appeared more than once",
            )
        )

    if score is not None and score <= rules.foundation_score_ceiling:
        # More testing would mostly confirm what is already known. Teach it.
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.TEACH_FOUNDATION,
                topic_uuid=snapshot.topic_uuid,
                reason_codes=[ReasonCode.RECENT_WEAK_EVIDENCE],
                urgency=0.8,
                note="the evidence suggests the basics are not yet in place",
            )
        )
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.SIMPLER_EXPLANATION,
                topic_uuid=snapshot.topic_uuid,
                urgency=0.6,
            )
        )

    elif snapshot.state in {MasteryState.EMERGING, MasteryState.DEVELOPING}:
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.TARGETED_PRACTICE,
                topic_uuid=snapshot.topic_uuid,
                subskills=coverage_module.weakest(snapshot.subskills),
                urgency=0.6,
                note="practice aimed at the parts the evidence is weakest on",
            )
        )

    # Stops the product re-teaching a student who already knows the material.
    thin = (
        snapshot.confidence is Confidence.LOW
        or summary.valid_events < active.gates.secure_minimum_events
    )
    if score is not None and score >= rules.evidence_gap_score_floor and thin:
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.NEEDS_MORE_EVIDENCE,
                topic_uuid=snapshot.topic_uuid,
                reason_codes=[ReasonCode.LOW_EVIDENCE_VARIETY],
                urgency=0.55,
                note="the answers so far are good but there are not many of them",
            )
        )

    # A specific, common shape, not general weakness.
    if (
        score is not None
        and score >= rules.transfer_practice_recall_floor
        and not summary.application_events
    ):
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.TRANSFER_PRACTICE,
                topic_uuid=snapshot.topic_uuid,
                reason_codes=[ReasonCode.NO_APPLICATION_EVIDENCE],
                urgency=0.6,
                note="recall is solid; nothing has been applied to a new case",
            )
        )

    # Parts of the topic the course map names and nobody has been asked about.
    if snapshot.uncovered_subskills:
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.NEEDS_MORE_EVIDENCE,
                topic_uuid=snapshot.topic_uuid,
                subskills=list(snapshot.uncovered_subskills),
                reason_codes=[ReasonCode.SUBSKILL_COVERAGE_INCOMPLETE],
                urgency=0.65,
                note="parts of this topic have not been assessed at all",
            )
        )

    # Topic-level only: Phase 6 owns the card schedule.
    since_success = days_since(snapshot.last_success_at, moment)
    if (
        since_success is not None
        and since_success >= rules.retention_risk_days
        and snapshot.state in {MasteryState.SECURE, MasteryState.STRONG}
    ):
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.TOPIC_RETENTION_RISK,
                topic_uuid=snapshot.topic_uuid,
                reason_codes=[ReasonCode.EVIDENCE_AGED],
                urgency=0.5,
                note=f"no successful work on this topic for {int(since_success)} days",
            )
        )
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.SCHEDULE_DELAYED_RETRIEVAL,
                topic_uuid=snapshot.topic_uuid,
                urgency=0.45,
            )
        )

    # Less of it, never none: Secure and Strong both decay without retrieval.
    if score is not None and score >= rules.deprioritize_score_floor and (
        snapshot.state is MasteryState.STRONG
    ):
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.STRONG_TOPIC_DEPRIORITIZE,
                topic_uuid=snapshot.topic_uuid,
                urgency=0.3,
                note="well evidenced; spend the time elsewhere and review later",
            )
        )
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.REDUCE_REPETITION,
                topic_uuid=snapshot.topic_uuid,
                urgency=0.3,
            )
        )
        signals.append(
            AdaptationSignal(
                signal_type=SignalType.INCREASE_DIFFICULTY,
                topic_uuid=snapshot.topic_uuid,
                urgency=0.35,
            )
        )

    prerequisite_signal = _prerequisite_signal(
        snapshot,
        prerequisites or {},
        prerequisite_evidence or {},
        active,
    )
    if prerequisite_signal is not None and snapshot.state in {
        MasteryState.EMERGING,
        MasteryState.DEVELOPING,
    }:
        signals.append(prerequisite_signal)

    signals.sort(key=lambda signal: signal.urgency, reverse=True)

    logger.info(
        "mastery.adaptation_signals",
        topic_uuid=str(snapshot.topic_uuid),
        state=snapshot.state.value,
        signals=[signal.signal_type.value for signal in signals],
        unresolved_misconceptions=len(unresolved),
    )
    return signals


def planner_feedback(
    snapshot: TopicMasterySnapshot,
    signals: Sequence[AdaptationSignal],
) -> dict:
    """The structured topic state Phase 4 consumes."""
    return {
        "topic_uuid": str(snapshot.topic_uuid),
        "mastery_state": snapshot.state.value,
        "mastery_score": snapshot.internal_score,
        "mastery_confidence": _confidence_number(snapshot.confidence),
        "last_assessed_at": (
            snapshot.last_assessed_at.isoformat()
            if snapshot.last_assessed_at
            else None
        ),
        "weak_subskills": coverage_module.weakest(snapshot.subskills),
        "strong_subskills": coverage_module.strongest(snapshot.subskills),
        "unevidenced_subskills": list(snapshot.uncovered_subskills),
        "unresolved_misconceptions": [
            record.code for record in snapshot.unresolved_misconceptions
        ],
        "recommended_action_types": [
            signal.signal_type.value for signal in signals
        ],
        "adaptation_reason_codes": sorted(
            {code.value for signal in signals for code in signal.reason_codes}
        ),
        "retrieval_need": any(
            signal.signal_type
            in {
                SignalType.TOPIC_RETENTION_RISK,
                SignalType.SCHEDULE_DELAYED_RETRIEVAL,
            }
            for signal in signals
        ),
        "mastery_policy_version": snapshot.mastery_policy_version,
    }


def _confidence_number(confidence: Confidence) -> float:
    """Phase 4's `mastery_confidence` is a float; this is the agreed mapping."""
    return {Confidence.LOW: 0.25, Confidence.MEDIUM: 0.6, Confidence.HIGH: 0.9}[
        confidence
    ]


def should_replan(
    changes: Sequence,
    policy: MasteryPolicy | None = None,
) -> bool:
    """Whether Phase 4 should be asked to look again."""
    del policy
    triggering = {
        "state_changed",
        "confidence_changed",
        "misconception_changed",
        "evidence_invalidated",
        "first_estimate",
    }
    return any(
        kind in triggering for change in changes for kind in change.change_kinds
    )
