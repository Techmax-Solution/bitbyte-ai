"""Which topics are worth revision time, and why.

The ordering problem this solves is not "which topic is the student worst at".
That question produces a plan that spends a week on the hardest topic and never
checks the four nobody has ever been asked about.

**Risk is a sum of named factors, multiplied by proximity.** Several usually
apply at once, and those are the interesting cases: a topic that is weakly
evidenced *and* stale *and* a prerequisite is a different proposition from one
that is merely weak, and an if/else ladder would lose exactly that.

Two kinds of risk that look similar and need opposite responses:

- **Weak** - the student has been assessed and struggled. Wants teaching and
  repair.
- **Never assessed** - nobody knows. Wants evidence, not remediation, and
  re-teaching it wastes the time of a student who may already know it.

And one that outranks both: a topic the uploaded material cannot teach. Nothing
can be practised into existence, so the answer is more material and no amount of
revision time substitutes for it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

import structlog

from app.mastery.schemas import Confidence, MasteryState, TopicMasterySnapshot
from app.revision.horizon import urgency
from app.revision.policy import RevisionPolicyConfig, get_policy
from app.revision.schemas import ExamHorizon, RiskFactor, TopicRisk

logger = structlog.get_logger(__name__)

# Coverage verdicts meaning the material cannot teach the topic.
BLOCKED_COVERAGE = frozenset({"missing", "insufficient", "none", "mention_only"})


def _days_since(moment: datetime | None, now: datetime) -> float | None:
    if moment is None:
        return None
    return max(0.0, (now - moment).total_seconds() / 86400.0)


def assess_topic(
    snapshot: TopicMasterySnapshot,
    horizon: ExamHorizon,
    now: datetime,
    coverage_status: str = "adequate",
    is_prerequisite_for: int = 0,
    mock_score: float | None = None,
    policy: RevisionPolicyConfig | None = None,
) -> TopicRisk:
    """How much one topic is worth spending revision time on.

    `mock_score` is this topic's share of a recent mock, where one exists.
    Mock weakness is weighted heavily because it is the most exam-like evidence
    available and the most recent.
    """
    active = policy or get_policy()
    weights = active.risk
    factors: list[RiskFactor] = []
    score = 0.0

    blocked = coverage_status in BLOCKED_COVERAGE
    if blocked:
        factors.append(RiskFactor.SOURCE_COVERAGE_GAP)

    never_assessed = snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE
    if never_assessed:
        # Missing evidence is a risk even when nothing suggests weakness. A
        # topic nobody has asked about is a topic nobody can vouch for.
        factors.append(RiskFactor.NEVER_ASSESSED)
        score += weights.never_assessed
    else:
        mastery = snapshot.internal_score
        mastery = mastery if mastery is not None else 0.0
        if mastery < weights.strong_score_floor:
            factors.append(RiskFactor.MASTERY_GAP)
            score += weights.mastery_gap * (1.0 - mastery)

    if snapshot.confidence is Confidence.LOW and not never_assessed:
        factors.append(RiskFactor.LOW_CONFIDENCE)
        score += weights.low_confidence

    stale_days = _days_since(snapshot.last_success_at, now)
    if stale_days is not None and stale_days >= weights.retrieval_overdue_days:
        factors.append(RiskFactor.RETRIEVAL_OVERDUE)
        # Scaled, so three weeks stale outranks two.
        score += weights.retrieval_overdue * min(
            1.0, stale_days / (weights.retrieval_overdue_days * 3)
        )

    unresolved = [m.code for m in snapshot.unresolved_misconceptions]
    if unresolved:
        factors.append(RiskFactor.UNRESOLVED_MISCONCEPTION)
        score += weights.unresolved_misconception

    if is_prerequisite_for and snapshot.state in {
        MasteryState.NOT_ENOUGH_EVIDENCE,
        MasteryState.EMERGING,
        MasteryState.DEVELOPING,
    }:
        # A weak foundation holding up other topics costs more than its own
        # marks: everything above it is harder than it needs to be.
        factors.append(RiskFactor.PREREQUISITE_RISK)
        score += weights.prerequisite_risk * min(1.0, is_prerequisite_for / 3)

    if snapshot.evidence_summary.recent_failures >= 2:
        factors.append(RiskFactor.RECENT_FAILURE)
        score += weights.recent_failure

    if not never_assessed and snapshot.evidence_summary.distinct_skill_types <= 1:
        factors.append(RiskFactor.CUMULATIVE_PRACTICE_GAP)
        score += weights.cumulative_practice_gap

    if mock_score is not None and mock_score < 0.5:
        factors.append(RiskFactor.MOCK_WEAKNESS)
        score += weights.mock_weakness * (1.0 - mock_score)

    score *= urgency(horizon, active)

    strong = (
        snapshot.state in {MasteryState.SECURE, MasteryState.STRONG}
        and RiskFactor.RETRIEVAL_OVERDUE not in factors
        and not unresolved
    )
    if strong:
        factors.append(RiskFactor.STRONG_TOPIC)

    if horizon.days_remaining is not None and horizon.days_remaining >= 0:
        factors.append(RiskFactor.ASSESSMENT_PROXIMITY)

    return TopicRisk(
        topic_uuid=snapshot.topic_uuid,
        title=snapshot.topic_title,
        score=round(min(score, 1.0), 4),
        factors=factors,
        mastery_state=snapshot.state,
        mastery_confidence=snapshot.confidence,
        days_since_retrieval=stale_days,
        unresolved_misconceptions=unresolved,
        coverage_blocked=blocked,
        never_assessed=never_assessed,
    )


def rank(
    snapshots: Sequence[TopicMasterySnapshot],
    horizon: ExamHorizon,
    now: datetime,
    coverage_by_topic: dict[UUID, str] | None = None,
    prerequisite_counts: dict[UUID, int] | None = None,
    mock_scores: dict[UUID, float] | None = None,
    policy: RevisionPolicyConfig | None = None,
) -> list[TopicRisk]:
    """Every topic, ordered by how much revision time it deserves."""
    active = policy or get_policy()
    coverage = coverage_by_topic or {}
    prerequisites = prerequisite_counts or {}
    mocks = mock_scores or {}

    risks = [
        assess_topic(
            snapshot,
            horizon,
            now,
            coverage_status=coverage.get(snapshot.topic_uuid, "adequate"),
            is_prerequisite_for=prerequisites.get(snapshot.topic_uuid, 0),
            mock_score=mocks.get(snapshot.topic_uuid),
            policy=active,
        )
        for snapshot in snapshots
    ]
    risks.sort(key=lambda item: item.score, reverse=True)

    logger.info(
        "revision.topics_ranked",
        topics=len(risks),
        high_risk=sum(1 for r in risks if r.is_high_risk),
        blocked=sum(1 for r in risks if r.coverage_blocked),
        days_remaining=horizon.days_remaining,
    )
    return risks


def high_risk(
    risks: Sequence[TopicRisk], policy: RevisionPolicyConfig | None = None
) -> list[TopicRisk]:
    """Topics worth protecting when time is short."""
    active = policy or get_policy()
    return [
        r for r in risks
        if r.score >= active.risk.high_risk_floor or r.coverage_blocked
    ]


def strong(risks: Sequence[TopicRisk]) -> list[TopicRisk]:
    """Topics the evidence already supports.

    These still earn a little time. Secure and Strong are statements about now,
    and both decay without retrieval, so the right answer is less work rather
    than none.
    """
    return [r for r in risks if RiskFactor.STRONG_TOPIC in r.factors]


def coverage_blocked(risks: Sequence[TopicRisk]) -> list[UUID]:
    """Topics no amount of revision can help, because nothing teaches them."""
    return [r.topic_uuid for r in risks if r.coverage_blocked]


def retrieval_targets(
    risks: Sequence[TopicRisk], policy: RevisionPolicyConfig | None = None
) -> list[UUID]:
    """Topics whose knowledge is probably intact but unexercised.

    Kept apart from weak topics on purpose: a strong topic gone quiet needs a
    retrieval prompt, not a lesson, and re-teaching it would waste the time of
    somebody who already knows it.
    """
    del policy
    return [
        r.topic_uuid
        for r in risks
        if RiskFactor.RETRIEVAL_OVERDUE in r.factors and not r.never_assessed
    ]


def cumulative_targets(risks: Sequence[TopicRisk], limit: int = 4) -> list[UUID]:
    """Topics worth mixing together in one practice.

    Drawn from what the student has actually been taught, and deliberately not
    the weakest topics: mixed practice tests whether concepts can be told apart
    under pressure, which needs topics that are known well enough to confuse.
    """
    eligible = [
        r for r in risks
        if not r.never_assessed
        and not r.coverage_blocked
        and r.mastery_state
        in {MasteryState.DEVELOPING, MasteryState.SECURE, MasteryState.STRONG}
    ]
    return [r.topic_uuid for r in eligible[:limit]]
