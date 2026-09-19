"""How much one observation is worth, and what a set of them shows.

Two layers.

**Weighting one event.** Each piece of evidence gets a weight saying how
*informative* it is - not how well the student did, which is a separate number.
The weight is a product of named factors, each computed by its own small
function so that a disputed estimate can be taken apart factor by factor rather
than defended as a whole.

**Reading a set of them.** The aggregate signals are what the state gates are
built on: how varied the evidence is, how much of it was unaided, whether any of
it survived a delay, whether the student has been right repeatedly across days
rather than repeatedly in one sitting.

Keeping these separate from the state decision is deliberate. The signals say
what the evidence contains; `engine.py` decides what that means. Mixing the two
produces a function nobody can test in pieces.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.assessments.schemas import EvidenceValidity, SkillType
from app.mastery.policy import MasteryPolicy
from app.mastery.schemas import EvidenceContribution, LearningEvidence
from app.tutor.schemas import CorrectnessState

# Skill types that demonstrate more than recognition. Used for the application
# gate: a topic cannot be Strong on recall alone.
APPLICATION_SKILLS = frozenset(
    {
        SkillType.APPLICATION,
        SkillType.ANALYSIS,
        SkillType.TRANSFER,
        SkillType.PROCEDURAL,
    }
)


# --- weighting one event ----------------------------------------------------------


def validity_factor(
    evidence: LearningEvidence, policy: MasteryPolicy
) -> tuple[float, str]:
    """How much a piece of evidence counts given its standing.

    Returns the factor and, when it is zero, the reason - because "excluded and
    why" is what makes a snapshot auditable. Silently dropping evidence is how
    a student ends up unable to find out why their estimate moved.
    """
    weights = policy.weights

    if evidence.is_supplementary:
        return weights.supplementary_factor, "supplementary_content"
    if evidence.validity is EvidenceValidity.INVALID:
        return weights.invalid_factor, "evidence_invalid"
    if evidence.validity is EvidenceValidity.DISPUTED:
        return weights.disputed_factor, ""
    return weights.valid_factor, ""


def source_factor(evidence: LearningEvidence, policy: MasteryPolicy) -> float:
    """How much weight this kind of activity carries.

    A scored quiz answer is the strongest observation the product makes; a
    flashcard tap is the weakest. This is where Phase 6's rule - that a
    flashcard response is weak evidence by itself - becomes arithmetic.
    """
    return policy.weights.source_factors.get(evidence.evidence_source, 0.5)


def quality_factor(evidence: LearningEvidence, policy: MasteryPolicy) -> float:
    """How trustworthy the material and the question behind it were.

    Both, multiplied. A well-built question on a badly-scanned page and a shaky
    question on a clean page are each compromised, and for different reasons.

    This scales how much the observation *tells you*, not whether the student
    was right. Source authority and student performance are different things,
    and confusing them would mean marking somebody down for their lecturer's
    photocopier.
    """
    weights = policy.weights
    material = weights.source_quality_factors.get(evidence.source_quality, 0.8)
    question = weights.question_quality_factors.get(evidence.question_quality, 0.85)
    return material * question


def difficulty_factor(evidence: LearningEvidence, policy: MasteryPolicy) -> float:
    return policy.weights.difficulty_factors.get(evidence.difficulty, 1.0)


def skill_factor(evidence: LearningEvidence, policy: MasteryPolicy) -> float:
    return policy.weights.skill_factors.get(evidence.skill_type, 1.0)


def independence_factor(evidence: LearningEvidence, policy: MasteryPolicy) -> float:
    """How much of the answer the student produced themselves.

    Hints and retries both reduce it, and neither reduces it to nothing. A
    student who worked through a hard question with help has demonstrated
    something real; treating that as worthless would teach them not to ask.
    """
    weights = policy.weights
    factor = weights.hint_factors.get(evidence.hint_level, 1.0)

    extra_attempts = max(0, evidence.attempt_number - 1)
    for _ in range(extra_attempts):
        factor *= weights.retry_factor_per_attempt

    return max(factor, weights.retry_factor_floor)


def recency_factor(
    evidence: LearningEvidence, now: datetime, policy: MasteryPolicy
) -> float:
    """How much influence evidence keeps as it ages.

    Exponential decay by half-life, floored. The floor is the important part:
    knowledge does not vanish because nobody asked about it, so old evidence
    keeps some weight forever and its age shows up mainly as reduced confidence.
    """
    recency = policy.recency
    age_days = max(0.0, (now - evidence.occurred_at).total_seconds() / 86400.0)
    decayed = 0.5 ** (age_days / recency.half_life_days)
    return max(decayed, recency.minimum_recency_factor)


def retrieval_factor(evidence: LearningEvidence, policy: MasteryPolicy) -> float:
    """What the spacing of a retrieval says about retention.

    Answering again five minutes after being corrected is relearning. Answering
    a week later is remembering. Counting them the same is how a deck-tapping
    session starts to look like durable knowledge.
    """
    weights = policy.weights
    if evidence.same_session_repeat:
        return weights.same_session_repeat_factor
    if evidence.is_delayed_retrieval:
        return weights.delayed_retrieval_bonus
    return 1.0


def weigh(
    evidence: LearningEvidence, now: datetime, policy: MasteryPolicy
) -> EvidenceContribution:
    """What one observation contributes, with every factor kept.

    The factors are stored rather than collapsed into the product because
    "why did this answer count for so little" has to be answerable, and a
    single number cannot answer it.
    """
    accuracy = evidence.normalized_accuracy
    if accuracy is None:
        return EvidenceContribution(
            evidence_uuid=evidence.uuid,
            source_event_uuid=evidence.source_event_uuid,
            accuracy=0.0,
            weight=0.0,
            excluded=True,
            exclusion_reason="no_demonstrated_response",
        )

    validity, exclusion = validity_factor(evidence, policy)
    source = source_factor(evidence, policy)
    quality = quality_factor(evidence, policy)
    difficulty = difficulty_factor(evidence, policy)
    skill = skill_factor(evidence, policy)
    independence = independence_factor(evidence, policy)
    recency = recency_factor(evidence, now, policy)
    retrieval = retrieval_factor(evidence, policy)

    weight = (
        validity * source * quality * difficulty * skill * independence
        * recency * retrieval
    )

    return EvidenceContribution(
        evidence_uuid=evidence.uuid,
        source_event_uuid=evidence.source_event_uuid,
        accuracy=accuracy,
        weight=round(weight, 6),
        excluded=weight <= 0.0,
        exclusion_reason=exclusion or ("zero_weight" if weight <= 0.0 else ""),
        validity_factor=validity,
        source_factor=source,
        quality_factor=quality,
        difficulty_factor=difficulty,
        skill_factor=skill,
        independence_factor=independence,
        recency_factor=round(recency, 6),
        retrieval_factor=retrieval,
    )


# --- reading a set of them --------------------------------------------------------


@dataclass(frozen=True)
class AggregateSignals:
    """What a body of evidence contains.

    Descriptive only. Nothing here decides a state; these are the facts the
    state gates are checked against, and keeping them separate is what makes
    both halves testable.
    """

    total_weight: float = 0.0
    weighted_accuracy: float = 0.0

    event_count: int = 0
    counted_count: int = 0
    excluded_count: int = 0
    disputed_count: int = 0
    invalid_count: int = 0

    independent_successes: int = 0
    hinted_successes: int = 0
    application_events: int = 0
    application_successes: int = 0
    delayed_retrieval_events: int = 0
    same_session_events: int = 0

    failures: int = 0
    recent_failures: int = 0
    recent_events: int = 0

    distinct_sources: int = 0
    distinct_skill_types: int = 0
    distinct_question_types: int = 0
    distinct_days: int = 0

    inconsistency: float = 0.0
    last_assessed_at: datetime | None = None
    last_success_at: datetime | None = None

    @property
    def varieties(self) -> int:
        """How many genuinely different ways the student has been asked.

        The maximum rather than the sum: three question types inside one quiz
        is one kind of situation, and adding the counts would let a single
        sitting look like broad evidence.
        """
        return max(
            self.distinct_sources,
            self.distinct_skill_types,
            self.distinct_question_types,
        )

    @property
    def hint_dependent_share(self) -> float:
        """Share of successes that needed help.

        90% accuracy reached mostly after hints is not the same demonstration
        as 90% reached unaided, and this is the number that says so.
        """
        successes = self.independent_successes + self.hinted_successes
        if not successes:
            return 0.0
        return self.hinted_successes / successes


def _is_success(evidence: LearningEvidence) -> bool:
    return evidence.correctness in {
        CorrectnessState.CORRECT,
        CorrectnessState.PARTIALLY_CORRECT,
    }


def summarise(
    evidence: Sequence[LearningEvidence],
    contributions: Sequence[EvidenceContribution],
    now: datetime,
    policy: MasteryPolicy,
) -> AggregateSignals:
    """Read a body of evidence into the facts the gates need.

    The weighted accuracy is the score's basis: each answer's correctness,
    weighted by how informative that answer was. Everything else describes the
    shape of the evidence, which is what stops a good mean from being mistaken
    for a good understanding.
    """
    by_uuid = {c.evidence_uuid: c for c in contributions}
    recent_cutoff = now - timedelta(days=policy.recency.recent_window_days)

    total_weight = 0.0
    weighted_sum = 0.0
    counted: list[tuple[float, float]] = []

    sources: set[str] = set()
    skills: set[str] = set()
    question_types: set[str] = set()
    days: set[str] = set()

    independent = hinted = application = application_success = 0
    delayed = same_session = failures = recent_failures = recent = 0
    disputed = invalid = excluded = 0
    last_assessed: datetime | None = None
    last_success: datetime | None = None

    for item in evidence:
        contribution = by_uuid.get(item.uuid)
        if contribution is None:
            continue

        if item.validity is EvidenceValidity.DISPUTED:
            disputed += 1
        if item.validity is EvidenceValidity.INVALID:
            invalid += 1

        if contribution.excluded or contribution.weight <= 0.0:
            excluded += 1
            continue

        total_weight += contribution.weight
        weighted_sum += contribution.weight * contribution.accuracy
        counted.append((contribution.weight, contribution.accuracy))

        sources.add(item.evidence_source.value)
        skills.add(item.skill_type.value)
        if item.question_type:
            question_types.add(item.question_type)
        days.add(item.occurred_at.date().isoformat())

        last_assessed = (
            item.occurred_at if last_assessed is None
            else max(last_assessed, item.occurred_at)
        )

        success = _is_success(item)
        if success:
            last_success = (
                item.occurred_at if last_success is None
                else max(last_success, item.occurred_at)
            )
            if item.is_independent:
                independent += 1
            else:
                hinted += 1
        else:
            failures += 1
            if item.occurred_at >= recent_cutoff:
                recent_failures += 1

        if item.skill_type in APPLICATION_SKILLS:
            application += 1
            if success:
                application_success += 1

        if item.is_delayed_retrieval:
            delayed += 1
        if item.same_session_repeat:
            same_session += 1
        if item.occurred_at >= recent_cutoff:
            recent += 1

    weighted_accuracy = weighted_sum / total_weight if total_weight else 0.0

    # Weighted spread of the accuracies. A student alternating right and wrong
    # has produced a less certain picture than one answering consistently, even
    # at the same mean, and confidence should reflect that.
    if total_weight > 0 and len(counted) > 1:
        variance = sum(
            weight * (accuracy - weighted_accuracy) ** 2 for weight, accuracy in counted
        ) / total_weight
        inconsistency = variance**0.5
    else:
        inconsistency = 0.0

    return AggregateSignals(
        total_weight=round(total_weight, 6),
        weighted_accuracy=round(weighted_accuracy, 6),
        event_count=len(evidence),
        counted_count=len(counted),
        excluded_count=excluded,
        disputed_count=disputed,
        invalid_count=invalid,
        independent_successes=independent,
        hinted_successes=hinted,
        application_events=application,
        application_successes=application_success,
        delayed_retrieval_events=delayed,
        same_session_events=same_session,
        failures=failures,
        recent_failures=recent_failures,
        recent_events=recent,
        distinct_sources=len(sources),
        distinct_skill_types=len(skills),
        distinct_question_types=len(question_types),
        distinct_days=len(days),
        inconsistency=round(inconsistency, 6),
        last_assessed_at=last_assessed,
        last_success_at=last_success,
    )


def days_since(moment: datetime | None, now: datetime) -> float | None:
    if moment is None:
        return None
    return max(0.0, (now - moment).total_seconds() / 86400.0)


def utcnow() -> datetime:
    return datetime.now(UTC)
