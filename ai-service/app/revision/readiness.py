"""How prepared the evidence says a student is.

Deterministic, versioned, and entirely arithmetic. No model is asked whether
somebody is ready for an exam - not here and not anywhere that feeds here. A
model may turn the reason codes into a sentence afterwards, and may never decide
them, because then the words and the estimate could disagree and only the words
are visible.

**Readiness is not a predicted grade.** It is a statement about the evidence
this system has gathered: how much of the course has usable material, how much
of it the student has been assessed on, how well, how recently, how
independently, and whether any of it has been tested in mixed or exam-like
conditions. It cannot know the paper, the marking, or the day.

**Readiness is not the mock score.** A mock is one observation, and a good one
over half a course says nothing about the other half. Its weight is capped
deliberately.

The shape mirrors Phase 8's mastery model, for the same reason: a weighted mean
produces a score, and gates decide what that score may claim. A course can
average well and still not support "Strong", because Strong is a claim about the
whole course and half of it may never have been assessed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID

import structlog

from app.mastery.schemas import Confidence, MasteryState, TopicMasterySnapshot
from app.revision.policy import (
    RevisionPolicyConfig,
    enter_threshold,
    get_policy,
    stay_threshold,
)
from app.revision.schemas import (
    ExamHorizon,
    ExamReadinessSnapshot,
    MissingEvidence,
    MockResult,
    ReadinessComponents,
    ReadinessReason,
    ReadinessState,
    TopicRisk,
)

logger = structlog.get_logger(__name__)

_LADDER = (
    ReadinessState.NOT_ENOUGH_EVIDENCE,
    ReadinessState.LIMITED,
    ReadinessState.DEVELOPING,
    ReadinessState.MODERATE,
    ReadinessState.STRONG,
)

# Material that cannot teach a topic.
UNUSABLE_COVERAGE = frozenset({"missing", "insufficient", "none", "mention_only"})


def evidence_hash(
    snapshots: Sequence[TopicMasterySnapshot], mocks: Sequence[MockResult]
) -> str:
    """Identify the exact evidence behind a snapshot.

    Lets a later rebuild tell "the policy changed" from "the evidence changed",
    which are the two explanations for a moved estimate and want different
    responses.
    """
    digest = hashlib.sha256()
    for s in sorted(snapshots, key=lambda x: str(x.topic_uuid)):
        digest.update(str(s.topic_uuid).encode())
        digest.update((s.evidence_snapshot_hash or s.state.value).encode())
    for m in sorted(mocks, key=lambda x: str(x.mock_uuid)):
        digest.update(str(m.mock_uuid).encode())
    return digest.hexdigest()[:32]


def _days_since(moment: datetime | None, now: datetime) -> float | None:
    if moment is None:
        return None
    return max(0.0, (now - moment).total_seconds() / 86400.0)


# --- the eight components ---------------------------------------------------------


def source_coverage_component(
    topic_uuids: Sequence[UUID], coverage_by_topic: dict[UUID, str]
) -> float:
    """Share of the confirmed course the material can actually teach.

    Asks whether the *material* covers the course. Whether the *student* has
    demonstrated anything is a separate question with a separate component, and
    merging them is how a thoroughly-taught, never-assessed course starts
    looking prepared.
    """
    if not topic_uuids:
        return 0.0
    usable = sum(
        1 for uuid in topic_uuids
        if coverage_by_topic.get(uuid, "adequate") not in UNUSABLE_COVERAGE
    )
    return round(usable / len(topic_uuids), 4)


def evidence_coverage_component(
    topic_uuids: Sequence[UUID], snapshots: Sequence[TopicMasterySnapshot]
) -> float:
    """Share of the course the student has been assessed on at all.

    The number that most often limits readiness, and the one a single strong
    mock cannot compensate for.
    """
    if not topic_uuids:
        return 0.0
    assessed = {
        s.topic_uuid for s in snapshots
        if s.state is not MasteryState.NOT_ENOUGH_EVIDENCE
    }
    return round(len(assessed & set(topic_uuids)) / len(topic_uuids), 4)


def mastery_component(
    snapshots: Sequence[TopicMasterySnapshot], policy: RevisionPolicyConfig
) -> float:
    """How well the assessed part of the course is known.

    Averaged over assessed topics only. Unassessed topics are absent here on
    purpose and are counted by `evidence_coverage_component` instead: scoring
    them as zero would conflate "does not know it" with "has not been asked",
    which are different findings needing different work.
    """
    del policy
    scored = [
        s.internal_score for s in snapshots
        if s.state is not MasteryState.NOT_ENOUGH_EVIDENCE
        and s.internal_score is not None
    ]
    if not scored:
        return 0.0
    return round(sum(scored) / len(scored), 4)


def recency_component(
    snapshots: Sequence[TopicMasterySnapshot],
    now: datetime,
    policy: RevisionPolicyConfig,
) -> float:
    """Whether what the student knows has been exercised lately.

    Fades from fresh to stale rather than falling off a cliff, and floored,
    because knowledge does not vanish because nobody asked. What this measures
    is the claim that they could do it *today* - which is what an exam asks.
    """
    rules = policy.recency
    assessed = [
        s for s in snapshots if s.state is not MasteryState.NOT_ENOUGH_EVIDENCE
    ]
    if not assessed:
        return 0.0

    scores = []
    for snapshot in assessed:
        days = _days_since(snapshot.last_success_at, now)
        if days is None:
            scores.append(rules.minimum_recency_factor)
        elif days <= rules.fresh_days:
            scores.append(1.0)
        elif days >= rules.stale_days:
            scores.append(rules.minimum_recency_factor)
        else:
            span = rules.stale_days - rules.fresh_days
            decayed = 1.0 - (days - rules.fresh_days) / span
            scores.append(max(rules.minimum_recency_factor, decayed))
    return round(sum(scores) / len(scores), 4)


def independence_component(snapshots: Sequence[TopicMasterySnapshot]) -> float:
    """Share of successes the student produced unaided.

    Success after several hints is real learning and is not the demonstration
    an exam asks for, where nobody is available to hint.
    """
    independent = sum(s.evidence_summary.independent_successes for s in snapshots)
    hinted = sum(s.evidence_summary.hinted_successes for s in snapshots)
    total = independent + hinted
    if not total:
        return 0.0
    return round(independent / total, 4)


def cumulative_practice_component(
    snapshots: Sequence[TopicMasterySnapshot], mocks: Sequence[MockResult]
) -> float:
    """Whether knowledge has been tested in mixed contexts.

    Ten multiple-choice questions on one topic are not cumulative practice
    however many there are. What counts is variety of skill and source, and any
    mock - which is mixed by construction.
    """
    if mocks:
        return 1.0

    assessed = [
        s for s in snapshots if s.state is not MasteryState.NOT_ENOUGH_EVIDENCE
    ]
    if not assessed:
        return 0.0

    varied = sum(
        1 for s in assessed
        if s.evidence_summary.distinct_skill_types >= 2
        and s.evidence_summary.distinct_sources >= 2
    )
    return round(varied / len(assessed), 4)


def mock_component(
    mocks: Sequence[MockResult], policy: RevisionPolicyConfig
) -> float:
    """What the mocks say, weighted by how exam-like each one was.

    A guided mock with hints and a timed independent one are different
    demonstrations. Scaled by scope too: a strong paper covering half the course
    is strong evidence about half the course.

    No mock is not a zero - it is an absence, handled by the weighting in
    `estimate` rather than recorded as failure.
    """
    if not mocks:
        return 0.0

    factors = policy.mock.mode_evidence_factors
    weighted = 0.0
    total_weight = 0.0
    for mock in mocks:
        if not mock.max_score or not mock.valid_question_count:
            continue
        share = mock.raw_score / mock.max_score
        weight = factors.get(mock.mode, 0.5) * max(0.2, mock.scope_coverage)
        weighted += share * weight
        total_weight += weight
    if not total_weight:
        return 0.0
    return round(weighted / total_weight, 4)


def evidence_quality_component(snapshots: Sequence[TopicMasterySnapshot]) -> float:
    """How trustworthy the evidence behind the estimate is.

    Disputed and invalidated evidence pulls this down. Part of what the estimate
    rests on being in question is itself worth reporting, rather than being
    absorbed silently into a slightly lower number.
    """
    assessed = [
        s for s in snapshots if s.state is not MasteryState.NOT_ENOUGH_EVIDENCE
    ]
    if not assessed:
        return 0.0

    valid = sum(s.evidence_summary.valid_events for s in assessed)
    disputed = sum(s.evidence_summary.disputed_events for s in assessed)
    invalid = sum(s.evidence_summary.invalid_events for s in assessed)
    total = valid + disputed + invalid
    if not total:
        return 0.0

    clean = valid / total
    # Confidence in the evidence also depends on it being varied: one kind of
    # question repeated is one kind of evidence repeated.
    varied = sum(
        1 for s in assessed if s.evidence_summary.distinct_skill_types >= 2
    ) / len(assessed)
    return round(0.7 * clean + 0.3 * varied, 4)


# --- putting them together --------------------------------------------------------


def _confidence(
    components: ReadinessComponents,
    snapshots: Sequence[TopicMasterySnapshot],
    mocks: Sequence[MockResult],
    now: datetime,
    policy: RevisionPolicyConfig,
) -> tuple[Confidence, list[ReadinessReason]]:
    """How much the readiness estimate should be trusted.

    About the evidence, never about the student. A course assessed thoroughly on
    half its topics supports a confident statement about that half and a
    low-confidence one about the course, and conflating those tells a student
    they are ready for material nobody has checked.
    """
    rules = policy.confidence
    reasons: list[ReadinessReason] = []
    assessed = [
        s for s in snapshots if s.state is not MasteryState.NOT_ENOUGH_EVIDENCE
    ]

    level = Confidence.LOW
    if (
        components.evidence_coverage >= rules.medium_minimum_evidence_coverage
        and len(assessed) >= rules.medium_minimum_topics
    ):
        level = Confidence.MEDIUM

    best_mock_scope = max((m.scope_coverage for m in mocks), default=0.0)
    if (
        components.evidence_coverage >= rules.high_minimum_evidence_coverage
        and len(assessed) >= rules.high_minimum_topics
        and components.source_coverage >= rules.high_minimum_source_coverage
        and (
            not rules.high_requires_mock
            or best_mock_scope >= rules.mock_scope_floor_for_high
        )
        and (
            not rules.high_requires_cumulative_practice
            or components.cumulative_practice >= 0.5
        )
    ):
        level = Confidence.HIGH

    if components.evidence_coverage < rules.medium_minimum_evidence_coverage:
        reasons.append(ReadinessReason.TOPICS_NEVER_ASSESSED)

    stale = [
        s for s in assessed
        if (_days_since(s.last_success_at, now) or 999) > rules.staleness_days
    ]
    if assessed and len(stale) / len(assessed) > 0.5:
        reasons.append(ReadinessReason.EVIDENCE_STALE)
        level = _lower(level)

    if any(s.evidence_summary.invalid_events for s in assessed):
        reasons.append(ReadinessReason.EVIDENCE_INVALIDATED)
        level = min(level, rules.invalidated_confidence_cap, key=lambda c: c.rank)

    if mocks and best_mock_scope < rules.mock_scope_floor_for_high:
        reasons.append(ReadinessReason.MOCK_SCOPE_PARTIAL)

    return level, reasons


def _lower(level: Confidence) -> Confidence:
    order = [Confidence.LOW, Confidence.MEDIUM, Confidence.HIGH]
    return order[max(0, order.index(level) - 1)]


def _candidate_state(
    score: float, previous: ReadinessState, policy: RevisionPolicyConfig
) -> ReadinessState:
    """The state the score alone would justify, with hysteresis."""
    held = previous if previous in _LADDER else ReadinessState.NOT_ENOUGH_EVIDENCE
    for state in reversed(_LADDER[2:]):
        threshold = (
            stay_threshold(state, policy)
            if _LADDER.index(held) >= _LADDER.index(state)
            else enter_threshold(state, policy)
        )
        if score >= threshold:
            return state
    return ReadinessState.LIMITED


def _apply_gates(
    state: ReadinessState,
    components: ReadinessComponents,
    confidence: Confidence,
    unassessed_share: float,
    policy: RevisionPolicyConfig,
) -> tuple[ReadinessState, list[ReadinessReason]]:
    """Hold a readiness claim down where the evidence does not support it.

    This is where "readiness is not the mock score" is enforced. A student can
    score well on everything they have attempted and still not be Strong,
    because Strong claims the whole course.
    """
    gates = policy.gates
    reasons: list[ReadinessReason] = []

    if state is ReadinessState.STRONG:
        blocked = False
        if components.evidence_coverage < gates.strong_minimum_evidence_coverage:
            reasons.append(ReadinessReason.TOPICS_NEVER_ASSESSED)
            blocked = True
        if components.source_coverage < gates.strong_minimum_source_coverage:
            reasons.append(ReadinessReason.SOURCE_COVERAGE_INCOMPLETE)
            blocked = True
        if confidence.rank < gates.strong_minimum_confidence.rank:
            blocked = True
        if unassessed_share > gates.strong_maximum_unassessed_share:
            blocked = True
        if (
            gates.strong_requires_cumulative_practice
            and components.cumulative_practice < 0.5
        ):
            reasons.append(ReadinessReason.NO_CUMULATIVE_PRACTICE)
            blocked = True
        if blocked:
            state = ReadinessState.MODERATE

    if state is ReadinessState.MODERATE:
        if components.evidence_coverage < gates.moderate_minimum_evidence_coverage:
            reasons.append(ReadinessReason.TOPICS_NEVER_ASSESSED)
            state = ReadinessState.DEVELOPING

    return state, reasons


def _missing_evidence(
    topic_uuids: Sequence[UUID],
    snapshots: Sequence[TopicMasterySnapshot],
    coverage_by_topic: dict[UUID, str],
    mocks: Sequence[MockResult],
    now: datetime,
    policy: RevisionPolicyConfig,
) -> list[MissingEvidence]:
    """What the estimate would be better for having.

    Listed explicitly rather than folded into a lower number. One figure hides
    uncertainty; a list of what is missing is what a student can act on.
    """
    by_uuid = {s.topic_uuid: s for s in snapshots}
    missing: list[MissingEvidence] = []

    for uuid in topic_uuids:
        snapshot = by_uuid.get(uuid)
        title = snapshot.topic_title if snapshot else ""
        if coverage_by_topic.get(uuid, "adequate") in UNUSABLE_COVERAGE:
            missing.append(MissingEvidence(
                topic_uuid=uuid, title=title, kind="source_coverage",
                detail="no usable material teaches this topic",
            ))
            continue
        if snapshot is None or snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE:
            missing.append(MissingEvidence(
                topic_uuid=uuid, title=title, kind="never_assessed",
                detail="has not been assessed yet",
            ))
            continue
        days = _days_since(snapshot.last_success_at, now)
        if days is not None and days > policy.confidence.staleness_days:
            missing.append(MissingEvidence(
                topic_uuid=uuid, title=title, kind="stale",
                detail=f"last successful work was {int(days)} days ago",
            ))

    if not mocks:
        missing.append(MissingEvidence(
            kind="no_mock", detail="no mock exam has been attempted",
        ))
    else:
        best = max(m.scope_coverage for m in mocks)
        if best < 1.0:
            missing.append(MissingEvidence(
                kind="mock_scope",
                detail=f"mocks covered {best:.0%} of the confirmed topics",
            ))
    return missing


def estimate(
    student_uuid: UUID,
    course_uuid: UUID,
    topic_uuids: Sequence[UUID],
    snapshots: Sequence[TopicMasterySnapshot],
    coverage_by_topic: dict[UUID, str] | None = None,
    mocks: Sequence[MockResult] = (),
    risks: Sequence[TopicRisk] = (),
    horizon: ExamHorizon | None = None,
    course_title: str = "",
    previous_state: ReadinessState = ReadinessState.NOT_ENOUGH_EVIDENCE,
    now: datetime | None = None,
    policy: RevisionPolicyConfig | None = None,
) -> ExamReadinessSnapshot:
    """What the evidence currently says about preparation for one course."""
    active = policy or get_policy()
    moment = now or datetime.now(UTC)
    coverage = coverage_by_topic or {}
    topics = list(topic_uuids)

    components = ReadinessComponents(
        source_coverage=source_coverage_component(topics, coverage),
        evidence_coverage=evidence_coverage_component(topics, snapshots),
        mastery=mastery_component(snapshots, active),
        recency=recency_component(snapshots, moment, active),
        independence=independence_component(snapshots),
        cumulative_practice=cumulative_practice_component(snapshots, mocks),
        mock_performance=mock_component(mocks, active),
        evidence_quality=evidence_quality_component(snapshots),
    )

    assessed = [
        s for s in snapshots if s.state is not MasteryState.NOT_ENOUGH_EVIDENCE
    ]
    gates = active.gates
    too_thin = (
        len(assessed) < gates.minimum_topics
        or components.evidence_coverage < gates.minimum_evidence_coverage
    )

    missing = _missing_evidence(topics, snapshots, coverage, mocks, moment, active)

    if too_thin:
        # Not a low score: nobody knows. Fabricating a percentage here would be
        # the most misleading thing this phase could produce.
        snapshot = ExamReadinessSnapshot(
            student_uuid=student_uuid,
            course_uuid=course_uuid,
            course_title=course_title,
            assessment_uuid=horizon.assessment_uuid if horizon else None,
            state=ReadinessState.NOT_ENOUGH_EVIDENCE,
            internal_score=None,
            display_score=None,
            confidence=Confidence.LOW,
            components=components,
            horizon=horizon,
            high_risk_topics=list(risks[:5]),
            missing_evidence=missing,
            limiting_reasons=[ReadinessReason.NOT_ENOUGH_EVIDENCE],
            topics_considered=len(topics),
            mocks_considered=len(mocks),
            computed_at=moment,
            evidence_snapshot_hash=evidence_hash(snapshots, mocks),
        )
        logger.info(
            "revision.readiness_estimated",
            course_uuid=str(course_uuid),
            state=snapshot.state.value,
            topics=len(topics),
            assessed=len(assessed),
        )
        return snapshot

    weights = active.weights
    # A course with no mock is not penalised as though it failed one: the mock
    # weight is redistributed across the components that do have evidence.
    mock_weight = weights.mock_performance if mocks else 0.0
    total_weight = weights.total() - (weights.mock_performance - mock_weight)

    score = (
        components.source_coverage * weights.source_coverage
        + components.evidence_coverage * weights.evidence_coverage
        + components.mastery * weights.mastery
        + components.recency * weights.recency
        + components.independence * weights.independence
        + components.cumulative_practice * weights.cumulative_practice
        + components.mock_performance * mock_weight
        + components.evidence_quality * weights.evidence_quality
    ) / total_weight

    confidence, confidence_reasons = _confidence(
        components, snapshots, mocks, moment, active
    )

    unassessed_share = 1.0 - components.evidence_coverage
    state = _candidate_state(score, previous_state, active)
    state, gate_reasons = _apply_gates(
        state, components, confidence, unassessed_share, active
    )

    supporting, limiting = _reasons(components, snapshots, mocks, moment, active)
    limiting = list(dict.fromkeys([*limiting, *gate_reasons, *confidence_reasons]))

    snapshot = ExamReadinessSnapshot(
        student_uuid=student_uuid,
        course_uuid=course_uuid,
        course_title=course_title,
        assessment_uuid=horizon.assessment_uuid if horizon else None,
        state=state,
        internal_score=round(score, 6),
        display_score=_display(state, score, active),
        confidence=confidence,
        components=components,
        horizon=horizon,
        high_risk_topics=[r for r in risks if r.is_high_risk][:8],
        strong_topic_uuids=[
            s.topic_uuid for s in snapshots
            if s.state in gates.secure_states
        ],
        missing_evidence=missing,
        supporting_reasons=supporting,
        limiting_reasons=limiting,
        topics_considered=len(topics),
        mocks_considered=len(mocks),
        computed_at=moment,
        evidence_snapshot_hash=evidence_hash(snapshots, mocks),
    )

    logger.info(
        "revision.readiness_estimated",
        course_uuid=str(course_uuid),
        state=state.value,
        confidence=confidence.value,
        score=snapshot.internal_score,
        evidence_coverage=components.evidence_coverage,
        source_coverage=components.source_coverage,
        mocks=len(mocks),
    )
    return snapshot


def _display(
    state: ReadinessState, score: float, policy: RevisionPolicyConfig
) -> int | None:
    """The percentage a student may be shown, inside the state's own band.

    Clamped for the same reason Phase 8 clamps its mastery display: a number and
    a word describing the same thing must not contradict each other. Withheld
    entirely where there is not enough evidence, because a figure there would be
    a claim nothing supports.
    """
    if state is ReadinessState.NOT_ENOUGH_EVIDENCE:
        return None
    t = policy.thresholds
    bands = {
        ReadinessState.LIMITED: (0.0, t.developing_enter),
        ReadinessState.DEVELOPING: (t.developing_enter, t.moderate_enter),
        ReadinessState.MODERATE: (t.moderate_enter, t.strong_enter),
        ReadinessState.STRONG: (t.strong_enter, 1.0),
    }
    low, high = bands[state]
    ceiling = high if state is ReadinessState.STRONG else high - 0.01
    return round(max(low, min(score, ceiling)) * 100)


def _reasons(
    components: ReadinessComponents,
    snapshots: Sequence[TopicMasterySnapshot],
    mocks: Sequence[MockResult],
    now: datetime,
    policy: RevisionPolicyConfig,
) -> tuple[list[ReadinessReason], list[ReadinessReason]]:
    """Why the estimate is what it is, as deterministic findings."""
    gates = policy.gates
    supporting: list[ReadinessReason] = []
    limiting: list[ReadinessReason] = []

    if components.source_coverage >= 0.85:
        supporting.append(ReadinessReason.BROAD_TOPIC_COVERAGE)
    else:
        limiting.append(ReadinessReason.SOURCE_COVERAGE_INCOMPLETE)

    secure = [s for s in snapshots if s.state in gates.secure_states]
    if snapshots and len(secure) / len(snapshots) >= 0.6:
        supporting.append(ReadinessReason.MOST_TOPICS_SECURE)

    weak = [
        s for s in snapshots
        if s.state in {MasteryState.EMERGING, MasteryState.DEVELOPING}
    ]
    if weak:
        limiting.append(ReadinessReason.WEAK_TOPICS_REMAIN)

    if components.recency >= 0.7:
        supporting.append(ReadinessReason.RECENT_RETRIEVAL)
    elif components.recency < 0.4:
        limiting.append(ReadinessReason.EVIDENCE_STALE)

    if components.independence >= 0.7:
        supporting.append(ReadinessReason.INDEPENDENT_PERFORMANCE)
    elif components.independence < 0.5:
        limiting.append(ReadinessReason.HINT_DEPENDENT)

    if components.cumulative_practice >= 0.5:
        supporting.append(ReadinessReason.CUMULATIVE_PRACTICE_DONE)
    else:
        limiting.append(ReadinessReason.NO_CUMULATIVE_PRACTICE)

    if mocks:
        if components.mock_performance >= 0.65:
            supporting.append(ReadinessReason.MOCK_EVIDENCE_GOOD)
    else:
        limiting.append(ReadinessReason.NO_MOCK_EVIDENCE)

    if any(s.unresolved_misconceptions for s in snapshots):
        limiting.append(ReadinessReason.UNRESOLVED_MISCONCEPTIONS)

    if components.evidence_coverage < 1.0:
        limiting.append(ReadinessReason.TOPICS_NEVER_ASSESSED)

    del now
    return list(dict.fromkeys(supporting)), list(dict.fromkeys(limiting))
