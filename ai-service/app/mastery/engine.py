"""The mastery calculation.

Deterministic, versioned, and entirely arithmetic. No language model is asked
how well a student understands anything - not here and not anywhere that feeds
here. A model may later turn the reason codes this produces into a readable
sentence, but it may never be the thing that decides them, because then the
explanation and the estimate could disagree and only the explanation is visible.

The calculation has two halves that answer different questions.

**The score** is a weighted mean of how right the answers were, where the weight
says how informative each answer was. That handles difficulty, hints, source
quality and age.

**The state** is not read off the score. It is gated on properties the score
cannot express: variety, independence, delayed retrieval, subskill coverage,
consistency. This is the answer to "8/10 = 80% mastery" - the same 8/10 means
different things, and the gates are where the difference lives. Ten easy
questions answered correctly in one sitting can produce an excellent score and
still not reach Secure, because nothing in that evidence shows the knowledge
survived the afternoon.

**Confidence is a third thing**, about the evidence rather than the student. One
correct hard answer might justify Developing at Low confidence. Twelve varied
delayed successes justify High confidence whatever the score.

Determinism is a requirement, not a nicety: given the same evidence, the same
policy version and the same timestamps, this must return exactly the same
result. A disputed estimate that cannot be reproduced cannot be defended.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

import structlog

from app.mastery import coverage as coverage_module
from app.mastery import misconceptions as misconception_module
from app.mastery.policy import (
    MasteryPolicy,
    enter_threshold,
    get_policy,
    stay_threshold,
)
from app.mastery.schemas import (
    Confidence,
    EvidenceSummary,
    LearningEvidence,
    MasteryState,
    MisconceptionRecord,
    ReasonCode,
    TopicMasterySnapshot,
)
from app.mastery.signals import (
    AggregateSignals,
    days_since,
    summarise,
    utcnow,
    weigh,
)

logger = structlog.get_logger(__name__)

# Ordered weakest to strongest, so a state can be stepped down by index.
_LADDER = (
    MasteryState.NOT_ENOUGH_EVIDENCE,
    MasteryState.EMERGING,
    MasteryState.DEVELOPING,
    MasteryState.SECURE,
    MasteryState.STRONG,
)


def _step_down(state: MasteryState) -> MasteryState:
    index = _LADDER.index(state)
    return _LADDER[max(0, index - 1)]


def evidence_hash(evidence: Sequence[LearningEvidence]) -> str:
    """Identify the exact evidence set behind a snapshot.

    Lets a later rebuild tell "the model changed" from "the evidence changed",
    which are the two explanations for a moved estimate and need different
    responses.
    """
    digest = hashlib.sha256()
    for item in sorted(evidence, key=lambda e: str(e.source_event_uuid)):
        digest.update(str(item.source_event_uuid).encode())
        digest.update(item.validity.value.encode())
    return digest.hexdigest()[:32]


def demonstration_breadth(
    signals: AggregateSignals,
    report: coverage_module.CoverageReport | None,
    policy: MasteryPolicy,
) -> float:
    """How much of what "understanding a topic" means has actually been shown.

    Accuracy answers "were the answers right". It cannot answer "right about
    how much, in how many ways, and did it last" - and a student who answered
    ten easy recognition questions correctly in one sitting has not demonstrated
    the same thing as one who applied the idea unaided three weeks running, even
    though both were right every time.

    So the raw accuracy is scaled by how broadly it was demonstrated. Without
    this the model would report a confident 100% next to a state of Developing,
    which is incoherent to anyone reading it: the number and the words would be
    describing different things.

    Floored well above zero, because narrow evidence is still evidence. This
    attenuates a claim; it does not deny it.
    """
    gates = policy.gates

    parts = [
        min(1.0, signals.varieties / max(1, gates.strong_minimum_varieties)),
        min(1.0, signals.distinct_days / max(1, gates.strong_minimum_distinct_days)),
        1.0 if signals.application_successes else 0.7,
        1.0 if signals.delayed_retrieval_events else 0.75,
        1.0 - min(0.4, signals.hint_dependent_share),
    ]
    if report is not None and report.is_structured:
        parts.append(report.ratio)

    breadth = sum(parts) / len(parts)
    return max(0.5, min(1.0, breadth))


def confidence_for(
    signals: AggregateSignals,
    now: datetime,
    policy: MasteryPolicy,
) -> tuple[Confidence, list[ReasonCode]]:
    """How much the estimate should be trusted.

    Built from the evidence, never from the score. A student can be plausibly
    Secure on thin evidence - the state describes what the answers suggest, and
    confidence describes how much there is to suggest it with.
    """
    rules = policy.confidence
    reasons: list[ReasonCode] = []

    level = Confidence.LOW
    if (
        signals.total_weight >= rules.medium_minimum_weight
        and signals.counted_count >= rules.medium_minimum_events
        and signals.varieties >= rules.medium_minimum_varieties
    ):
        level = Confidence.MEDIUM

    if (
        signals.total_weight >= rules.high_minimum_weight
        and signals.counted_count >= rules.high_minimum_events
        and signals.varieties >= rules.high_minimum_varieties
        and signals.distinct_days >= rules.high_minimum_distinct_days
        and signals.independent_successes >= rules.high_minimum_independent
        and signals.inconsistency <= rules.maximum_inconsistency_for_high
    ):
        level = Confidence.HIGH

    if level is not Confidence.HIGH and signals.varieties <= 1:
        reasons.append(ReasonCode.LOW_EVIDENCE_VARIETY)

    # Evidence that all arrived in one sitting says little about retention,
    # whatever its volume.
    if signals.distinct_days <= 1 and signals.counted_count > 1:
        reasons.append(ReasonCode.SAME_SESSION_ONLY)
        level = min(level, Confidence.MEDIUM, key=lambda c: c.rank)

    # Age reduces confidence rather than the estimate: the question is what the
    # student understands now, and nobody has asked recently.
    stale_days = days_since(signals.last_assessed_at, now)
    if stale_days is not None and stale_days > rules.staleness_days:
        reasons.append(ReasonCode.EVIDENCE_AGED)
        level = _lower(level)

    # Part of what the estimate rests on is itself in question.
    if signals.disputed_count or signals.invalid_count:
        if signals.invalid_count:
            reasons.append(ReasonCode.EVIDENCE_INVALIDATED)
        level = min(level, rules.disputed_confidence_cap, key=lambda c: c.rank)

    return level, reasons


def _lower(level: Confidence) -> Confidence:
    order = [Confidence.LOW, Confidence.MEDIUM, Confidence.HIGH]
    return order[max(0, order.index(level) - 1)]


def _candidate_state(
    score: float, previous: MasteryState, policy: MasteryPolicy
) -> MasteryState:
    """The state the score alone would justify, with hysteresis.

    Entering a state takes a clearly better score than keeping one already held.
    Without that gap a student sitting near a boundary flickers between two
    states with every answer, which reads as the system being arbitrary rather
    than as their understanding being borderline.

    The floor is `EMERGING`, never `NOT_ENOUGH_EVIDENCE`. This function is only
    reached once the evidence floor has been cleared, and at that point a low
    score means the student is finding the topic hard - which is a finding, and
    a different one from "nobody has asked". Returning "not enough evidence" for
    a student who has answered eight questions badly would hide the clearest
    signal the system has that they need help.
    """
    held = previous if previous in _LADDER else MasteryState.NOT_ENOUGH_EVIDENCE

    for state in reversed(_LADDER[2:]):
        threshold = (
            stay_threshold(state, policy)
            if _LADDER.index(held) >= _LADDER.index(state)
            else enter_threshold(state, policy)
        )
        if score >= threshold:
            return state
    return MasteryState.EMERGING


def _apply_gates(
    state: MasteryState,
    signals: AggregateSignals,
    confidence: Confidence,
    policy: MasteryPolicy,
) -> tuple[MasteryState, list[ReasonCode]]:
    """Hold a state down when the evidence does not support the claim.

    Each gate is a specific claim being checked. Secure claims repeated success
    with reasonable independence across more than one day. Strong additionally
    claims breadth and durability. A good score is necessary for neither.
    """
    gates = policy.gates
    reasons: list[ReasonCode] = []

    if state is MasteryState.STRONG:
        blocked = False
        if signals.counted_count < gates.strong_minimum_events:
            blocked = True
        if signals.total_weight < gates.strong_minimum_weight:
            blocked = True
        if signals.independent_successes < gates.strong_minimum_independent:
            blocked = True
        if signals.distinct_days < gates.strong_minimum_distinct_days:
            blocked = True
        if signals.varieties < gates.strong_minimum_varieties:
            reasons.append(ReasonCode.LOW_EVIDENCE_VARIETY)
            blocked = True
        if gates.strong_requires_application and not signals.application_successes:
            reasons.append(ReasonCode.NO_APPLICATION_EVIDENCE)
            blocked = True
        if (
            gates.strong_requires_delayed_retrieval
            and not signals.delayed_retrieval_events
        ):
            reasons.append(ReasonCode.NO_DELAYED_RETRIEVAL)
            blocked = True
        if confidence.rank < gates.strong_minimum_confidence.rank:
            blocked = True
        if blocked:
            state = MasteryState.SECURE

    if state is MasteryState.SECURE:
        blocked = False
        if signals.counted_count < gates.secure_minimum_events:
            blocked = True
        if signals.total_weight < gates.secure_minimum_weight:
            blocked = True
        if signals.independent_successes < gates.secure_minimum_independent:
            blocked = True
        if signals.distinct_days < gates.secure_minimum_distinct_days:
            reasons.append(ReasonCode.SAME_SESSION_ONLY)
            blocked = True
        if confidence.rank < gates.secure_minimum_confidence.rank:
            blocked = True
        if signals.hint_dependent_share > gates.maximum_hint_dependent_share:
            reasons.append(ReasonCode.HINT_DEPENDENT_SUCCESS)
            blocked = True
        if blocked:
            state = MasteryState.DEVELOPING

    return state, reasons


def _reason_codes(
    signals: AggregateSignals,
    records: Sequence[MisconceptionRecord],
    report: coverage_module.CoverageReport,
    policy: MasteryPolicy,
) -> list[ReasonCode]:
    """Why the estimate is what it is, as deterministic findings.

    Every code here is the output of a check over the evidence. This is what a
    student-facing explanation is built from, and building it the other way
    round - writing a sentence and picking codes to match - is how an
    explanation ends up describing something the model did not do.
    """
    reasons: list[ReasonCode] = []

    if signals.independent_successes >= 2 and signals.recent_events:
        reasons.append(ReasonCode.RECENT_INDEPENDENT_SUCCESS)
    if signals.application_successes:
        reasons.append(ReasonCode.APPLICATION_SUCCESS)
    if signals.delayed_retrieval_events:
        reasons.append(ReasonCode.DELAYED_RETRIEVAL_SUCCESS)
    if signals.distinct_days >= 3 and signals.independent_successes >= 3:
        reasons.append(ReasonCode.REPEATED_SUCCESS_OVER_TIME)
    if signals.varieties >= 3:
        reasons.append(ReasonCode.VARIED_EVIDENCE)

    if signals.recent_failures >= 2:
        reasons.append(ReasonCode.REPEATED_RECENT_FAILURE)
    elif signals.recent_failures:
        reasons.append(ReasonCode.RECENT_WEAK_EVIDENCE)

    if any(record.is_unresolved for record in records):
        reasons.append(ReasonCode.UNRESOLVED_MISCONCEPTION)
    if any(record.status.value == "resolved" for record in records):
        reasons.append(ReasonCode.MISCONCEPTION_RESOLVED)

    if signals.hint_dependent_share > policy.gates.maximum_hint_dependent_share:
        reasons.append(ReasonCode.HINT_DEPENDENT_SUCCESS)
    if report.has_gaps:
        reasons.append(ReasonCode.SUBSKILL_COVERAGE_INCOMPLETE)
    if report.scope_expanded:
        reasons.append(ReasonCode.SCOPE_EXPANDED)
    if signals.invalid_count:
        reasons.append(ReasonCode.EVIDENCE_INVALIDATED)

    return list(dict.fromkeys(reasons))


def display_percentage(
    state: MasteryState, score: float | None, policy: MasteryPolicy
) -> int | None:
    """The number to show beside the state, kept inside that state's band.

    A student reading "Developing, 89%" will reasonably ask why they are not
    Secure. The real answer is that their evidence covers one corner of the
    topic - which the 89% does not convey, because it is an accuracy and they
    will read it as a mastery. Clamping into the band makes the pair say one
    thing instead of two.

    The raw `internal_score` is untouched and remains what a rebuild is checked
    against. This is presentation, and it is done here rather than in the
    frontend so that every client shows the same number.
    """
    if score is None or state is MasteryState.NOT_ENOUGH_EVIDENCE:
        return None

    bands = {
        MasteryState.EMERGING: (0.0, policy.thresholds.developing_enter),
        MasteryState.DEVELOPING: (
            policy.thresholds.developing_enter,
            policy.thresholds.secure_enter,
        ),
        MasteryState.SECURE: (
            policy.thresholds.secure_enter,
            policy.thresholds.strong_enter,
        ),
        MasteryState.STRONG: (policy.thresholds.strong_enter, 1.0),
    }
    low, high = bands[state]
    # Stop just below the next band so the boundary value never appears under
    # the lower state.
    ceiling = high if state is MasteryState.STRONG else high - 0.01
    return round(max(low, min(score, ceiling)) * 100)


def _summary(signals: AggregateSignals) -> EvidenceSummary:
    return EvidenceSummary(
        total_events=signals.event_count,
        valid_events=signals.counted_count,
        disputed_events=signals.disputed_count,
        invalid_events=signals.invalid_count,
        excluded_events=signals.excluded_count,
        recent_events=signals.recent_events,
        independent_successes=signals.independent_successes,
        hinted_successes=signals.hinted_successes,
        application_events=signals.application_events,
        delayed_retrieval_events=signals.delayed_retrieval_events,
        same_session_events=signals.same_session_events,
        failures=signals.failures,
        recent_failures=signals.recent_failures,
        distinct_sources=signals.distinct_sources,
        distinct_skill_types=signals.distinct_skill_types,
        distinct_question_types=signals.distinct_question_types,
        distinct_days=signals.distinct_days,
        effective_weight=signals.total_weight,
    )


def estimate(
    evidence: Sequence[LearningEvidence],
    topic_uuid: UUID,
    student_uuid: UUID,
    course_uuid: UUID | None = None,
    topic_title: str = "",
    expected_subskills: Sequence[str] = (),
    previously_expected_subskills: Sequence[str] = (),
    previous_state: MasteryState = MasteryState.NOT_ENOUGH_EVIDENCE,
    now: datetime | None = None,
    policy: MasteryPolicy | None = None,
) -> TopicMasterySnapshot:
    """What the evidence currently says about one topic.

    `previous_state` feeds the hysteresis and nothing else: it decides which
    threshold applies, never what the evidence means. Passing the wrong one
    changes stability, not correctness.
    """
    active = policy or get_policy()
    moment = now or utcnow()

    contributions = [weigh(item, moment, active) for item in evidence]
    signals = summarise(evidence, contributions, moment, active)
    records = misconception_module.aggregate(evidence, moment, active, topic_uuid)
    report = coverage_module.assess(
        evidence, expected_subskills, previously_expected_subskills
    )

    gates = active.gates
    below_floor = (
        signals.total_weight < gates.minimum_evidence_weight
        or signals.counted_count < gates.minimum_evidence_events
    )

    if below_floor:
        # The honest answer is that nobody knows. Not zero: a topic nobody has
        # been asked about has not been failed, and displaying 0% would be a
        # claim about the student that no evidence supports.
        snapshot = TopicMasterySnapshot(
            student_uuid=student_uuid,
            course_uuid=course_uuid,
            topic_uuid=topic_uuid,
            topic_title=topic_title,
            state=MasteryState.NOT_ENOUGH_EVIDENCE,
            internal_score=None,
            confidence=Confidence.LOW,
            uncovered_subskills=list(report.uncovered),
            evidence_summary=_summary(signals),
            misconceptions=records,
            reason_codes=[ReasonCode.NOT_ENOUGH_EVIDENCE],
            last_assessed_at=signals.last_assessed_at,
            last_success_at=signals.last_success_at,
            computed_at=moment,
            evidence_snapshot_hash=evidence_hash(evidence),
            contributions=contributions,
        )
        logger.info(
            "mastery.estimated",
            topic_uuid=str(topic_uuid),
            state=snapshot.state.value,
            events=signals.event_count,
            counted=signals.counted_count,
            weight=signals.total_weight,
        )
        return snapshot

    score = max(
        0.0,
        signals.weighted_accuracy * demonstration_breadth(signals, report, active)
        - misconception_module.penalty(records, active),
    )

    confidence, confidence_reasons = confidence_for(signals, moment, active)
    confidence = coverage_module.caps_confidence(report, confidence, active)

    state = _candidate_state(score, previous_state, active)
    state, gate_reasons = _apply_gates(state, signals, confidence, active)
    state = coverage_module.caps_state(report, state, active)

    # A run of recent failures should register even where the long history is
    # good. Not a collapse - one step, once - because months of evidence is not
    # undone by a bad week, and a bad week is not nothing either.
    if signals.recent_failures >= 2 and state in {
        MasteryState.SECURE,
        MasteryState.STRONG,
    }:
        state = _step_down(state)
        gate_reasons.append(ReasonCode.REPEATED_RECENT_FAILURE)

    reasons = _reason_codes(signals, records, report, active)
    reasons = list(dict.fromkeys([*reasons, *gate_reasons, *confidence_reasons]))

    subskills = coverage_module.per_subskill(
        evidence,
        expected_subskills,
        lambda slice_: _score_slice(slice_, moment, active),
        active,
    )

    snapshot = TopicMasterySnapshot(
        student_uuid=student_uuid,
        course_uuid=course_uuid,
        topic_uuid=topic_uuid,
        topic_title=topic_title,
        state=state,
        internal_score=round(score, 6),
        display_score=display_percentage(state, score, active),
        confidence=confidence,
        subskills=subskills,
        uncovered_subskills=list(report.uncovered),
        evidence_summary=_summary(signals),
        misconceptions=records,
        reason_codes=reasons,
        last_assessed_at=signals.last_assessed_at,
        last_success_at=signals.last_success_at,
        computed_at=moment,
        evidence_snapshot_hash=evidence_hash(evidence),
        contributions=contributions,
        metadata={"coverage_ratio": f"{report.ratio:.4f}"},
    )

    logger.info(
        "mastery.estimated",
        topic_uuid=str(topic_uuid),
        state=state.value,
        confidence=confidence.value,
        score=snapshot.internal_score,
        events=signals.event_count,
        counted=signals.counted_count,
        weight=signals.total_weight,
        reasons=[code.value for code in reasons],
    )
    return snapshot


def _score_slice(
    evidence: Sequence[LearningEvidence], now: datetime, policy: MasteryPolicy
) -> tuple[MasteryState, float | None, Confidence, float]:
    """Estimate one subskill using the same rules as the whole topic.

    The same calculation over a subset rather than a simpler second one, so a
    subskill and its parent can never disagree about what the same evidence
    means.
    """
    contributions = [weigh(item, now, policy) for item in evidence]
    signals = summarise(evidence, contributions, now, policy)
    records = misconception_module.aggregate(evidence, now, policy)

    if (
        signals.total_weight < policy.gates.minimum_evidence_weight
        or signals.counted_count < policy.gates.minimum_evidence_events
    ):
        return (
            MasteryState.NOT_ENOUGH_EVIDENCE,
            None,
            Confidence.LOW,
            signals.total_weight,
        )

    score = max(
        0.0,
        signals.weighted_accuracy * demonstration_breadth(signals, None, policy)
        - misconception_module.penalty(records, policy),
    )
    confidence, _ = confidence_for(signals, now, policy)
    state = _candidate_state(score, MasteryState.NOT_ENOUGH_EVIDENCE, policy)
    state, _ = _apply_gates(state, signals, confidence, policy)

    return state, round(score, 6), confidence, signals.total_weight
