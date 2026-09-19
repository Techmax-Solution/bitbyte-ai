"""Composing a mock exam, before any question exists.

The blueprint is built and checked first because arithmetic about marks, counts
and durations is cheap to get right here and expensive to discover wrong after
paying to generate fifty questions. None of it goes near a model: totals are
addition, and a model asked to add would occasionally be wrong in a way nobody
would check.

**A mock simulates the breadth of a course.** Topic weights follow the confirmed
map and the material that can actually support questions - deliberately *not*
the student's weakest topics. A paper made of somebody's four worst areas
simulates nothing, and would tell them their preparation is worse than it is.
Targeted weakness practice is valuable and belongs outside the mock.

**Coverage is disclosed, never implied.** Where only part of the course has
usable material, a reduced-scope mock may still be worth sitting, but it is
labelled with the share it covers. A partial mock presented as a full one is
the most misleading artefact this product could produce.

Nothing here predicts anything. Past papers may inform the *shape* of a mock -
that a course tends to ask short answers and worked SQL - and may never be used
to claim a topic will appear.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID

import structlog

from app.assessments.schemas import QuestionType
from app.mastery.schemas import Confidence
from app.revision.policy import RevisionPolicyConfig, get_policy
from app.revision.schemas import (
    MockEligibility,
    MockExamBlueprint,
    MockMode,
)

logger = structlog.get_logger(__name__)

# Question types a written paper actually uses. Ordering and matching are
# excluded by default: they suit a quiz and rarely resemble an exam question.
DEFAULT_MOCK_TYPES = (
    QuestionType.MULTIPLE_CHOICE,
    QuestionType.SHORT_ANSWER,
    QuestionType.SCENARIO,
    QuestionType.WORKED,
    QuestionType.NUMERIC,
    QuestionType.CODE_OUTPUT,
)

# Coverage verdicts meaning a topic cannot support mock questions.
UNUSABLE_COVERAGE = frozenset({"missing", "insufficient", "none", "mention_only"})


def assess_eligibility(
    topic_uuids: Sequence[UUID],
    coverage_by_topic: dict[UUID, str],
    policy: RevisionPolicyConfig | None = None,
) -> MockEligibility:
    """Whether a mock worth sitting can be built from this course.

    Three outcomes rather than two. A course can be fully coverable, coverable
    in part - where a reduced-scope mock is offered with its limitation stated -
    or too thin to simulate at all, where the honest answer is that there is not
    enough material yet.
    """
    active = policy or get_policy()
    rules = active.mock

    if not topic_uuids:
        return MockEligibility(
            eligible=False,
            reason="no_confirmed_topics",
            confidence=Confidence.LOW,
        )

    covered = [
        uuid for uuid in topic_uuids
        if coverage_by_topic.get(uuid, "adequate") not in UNUSABLE_COVERAGE
    ]
    missing = [uuid for uuid in topic_uuids if uuid not in set(covered)]
    ratio = len(covered) / len(topic_uuids)

    if ratio < rules.minimum_viable_coverage:
        return MockEligibility(
            eligible=False,
            reason="insufficient_source_coverage",
            confirmed_topic_coverage=round(ratio, 4),
            covered_topic_uuids=covered,
            missing_topic_uuids=missing,
            confidence=Confidence.LOW,
        )

    full_scope = ratio >= rules.minimum_scope_coverage
    confidence = (
        Confidence.HIGH if ratio >= 0.9
        else Confidence.MEDIUM if full_scope
        else Confidence.LOW
    )

    return MockEligibility(
        eligible=True,
        reason="" if full_scope else "reduced_scope_only",
        confirmed_topic_coverage=round(ratio, 4),
        covered_topic_uuids=covered,
        missing_topic_uuids=missing,
        confidence=confidence,
        reduced_scope_available=not full_scope,
    )


def _allocate(
    covered: Sequence[UUID],
    question_count: int,
    weights: dict[UUID, float] | None,
    policy: RevisionPolicyConfig,
) -> dict[UUID, int]:
    """How many questions each topic gets.

    Proportional to the topic's weight in the course, then capped so no single
    topic dominates however heavily it is weighted, then floored so every
    covered topic appears at least once. The floor matters most: a mock that
    silently omits a topic tells the student nothing about it while looking
    complete.
    """
    rules = policy.mock
    if not covered:
        return {}

    share = weights or dict.fromkeys(covered, 1.0)
    total = sum(share.get(uuid, 1.0) for uuid in covered) or 1.0
    ceiling = max(1, int(question_count * effective_topic_share(len(covered), policy)))

    allocation: dict[UUID, int] = {}
    for uuid in covered:
        raw = question_count * (share.get(uuid, 1.0) / total)
        allocation[uuid] = max(
            rules.minimum_questions_per_topic, min(ceiling, round(raw))
        )

    # Rounding and the floor rarely sum to the request. Adjust against the
    # largest allocations so the correction lands where it is least visible.
    drift = question_count - sum(allocation.values())
    order = sorted(covered, key=lambda u: allocation[u], reverse=True)
    index = 0
    while drift != 0 and order:
        uuid = order[index % len(order)]
        if drift > 0 and allocation[uuid] < ceiling:
            allocation[uuid] += 1
            drift -= 1
        elif drift < 0 and allocation[uuid] > rules.minimum_questions_per_topic:
            allocation[uuid] -= 1
            drift += 1
        index += 1
        if index > len(order) * question_count:
            break  # Cannot be satisfied within the caps; report what we have.
    return allocation


def effective_topic_share(topic_count: int, policy: RevisionPolicyConfig) -> float:
    """The largest share one topic may take, given how many there are.

    The configured cap stops a mock being dominated by one topic. With few
    topics it is unsatisfiable - two topics must take half each - so the cap
    cannot fall below an even split. Without this, every reduced-scope
    blueprint would be built and then rejected by its own validator.
    """
    if topic_count <= 0:
        return 1.0
    return max(policy.mock.maximum_topic_share, 1.0 / topic_count)


def _distribute(mix: dict[str, float], count: int) -> dict[str, int]:
    """Turn a mix of shares into whole numbers of questions that sum correctly."""
    if count <= 0:
        return {}
    out = {name: int(count * share) for name, share in mix.items()}
    drift = count - sum(out.values())
    for name in sorted(mix, key=lambda n: mix[n], reverse=True):
        if drift <= 0:
            break
        out[name] += 1
        drift -= 1
    return {name: n for name, n in out.items() if n}


def build(
    course_uuid: UUID,
    student_uuid: UUID,
    topic_uuids: Sequence[UUID],
    coverage_by_topic: dict[UUID, str],
    assessment_uuid: UUID | None = None,
    topic_weights: dict[UUID, float] | None = None,
    question_count: int | None = None,
    duration_minutes: int | None = None,
    mode: MockMode = MockMode.TIMED,
    allowed_question_types: Sequence[QuestionType] | None = None,
    marks_per_question: float = 1.0,
    accept_reduced_scope: bool = False,
    course_map_version: int = 0,
    source_snapshot: str = "",
    now: datetime | None = None,
    policy: RevisionPolicyConfig | None = None,
) -> tuple[MockExamBlueprint | None, MockEligibility]:
    """Compose a mock, or explain why one cannot be composed.

    Returns the blueprint and the eligibility that produced it, so a caller that
    gets nothing can say why. A reduced-scope mock is only built when the caller
    explicitly accepts it: proceeding by default would silently hand somebody a
    partial simulation.
    """
    active = policy or get_policy()
    rules = active.mock
    eligibility = assess_eligibility(topic_uuids, coverage_by_topic, active)

    if not eligibility.eligible:
        logger.info(
            "revision.mock_blocked",
            course_uuid=str(course_uuid),
            reason=eligibility.reason,
            coverage=eligibility.confirmed_topic_coverage,
        )
        return None, eligibility

    reduced = eligibility.reduced_scope_available
    if reduced and not accept_reduced_scope:
        # Possible, but not without being asked. The student decides whether a
        # partial simulation is worth sitting.
        return None, eligibility

    count = question_count or rules.default_question_count
    count = max(rules.minimum_question_count, min(rules.maximum_question_count, count))

    covered = list(eligibility.covered_topic_uuids)
    allocation = _allocate(covered, count, topic_weights, active)
    actual = sum(allocation.values())

    warnings: list[str] = []
    if reduced:
        warnings.append(
            f"covers {eligibility.confirmed_topic_coverage:.0%} of the confirmed "
            "course topics with usable source evidence"
        )
    if actual != count:
        warnings.append(
            f"topic caps allow {actual} questions where {count} were requested"
        )

    blueprint = MockExamBlueprint(
        course_uuid=course_uuid,
        student_uuid=student_uuid,
        assessment_uuid=assessment_uuid,
        topic_uuids=covered,
        topic_weights={str(k): round(v / actual, 4) for k, v in allocation.items()}
        if actual
        else {},
        question_count=actual,
        duration_minutes=duration_minutes or rules.default_duration_minutes,
        marks_total=round(actual * marks_per_question, 2),
        mode=mode,
        allowed_question_types=list(allowed_question_types or DEFAULT_MOCK_TYPES),
        difficulty_distribution=_distribute(rules.difficulty_mix, actual),
        skill_distribution=_distribute(rules.skill_mix, actual),
        scope_coverage=eligibility.confirmed_topic_coverage,
        covered_topic_uuids=covered,
        uncovered_topic_uuids=list(eligibility.missing_topic_uuids),
        reduced_scope=reduced,
        source_snapshot=source_snapshot,
        course_map_version=course_map_version,
        blueprint_version=active.blueprint_version,
        generated_at=now or datetime.now(UTC),
        warnings=warnings,
    )

    logger.info(
        "revision.mock_blueprint_built",
        course_uuid=str(course_uuid),
        questions=blueprint.question_count,
        topics=len(covered),
        scope_coverage=blueprint.scope_coverage,
        reduced_scope=reduced,
        mode=mode.value,
    )
    return blueprint, eligibility


def validate(
    blueprint: MockExamBlueprint, policy: RevisionPolicyConfig | None = None
) -> list[str]:
    """Everything wrong with a blueprint, as a list of plain problems.

    Checked before generation rather than after, and checked arithmetically.
    An empty list means the composition is internally consistent - not that the
    material can fill it, which only generation can establish.
    """
    active = policy or get_policy()
    rules = active.mock
    problems: list[str] = []

    if blueprint.question_count < rules.minimum_question_count:
        problems.append(
            f"only {blueprint.question_count} questions; "
            f"{rules.minimum_question_count} is the minimum worth sitting"
        )
    if blueprint.question_count > rules.maximum_question_count:
        problems.append(f"{blueprint.question_count} questions exceeds the maximum")

    if not blueprint.topic_uuids:
        problems.append("no topics with usable source evidence")

    allocated = sum(blueprint.topic_weights.values())
    if blueprint.topic_weights and abs(allocated - 1.0) > 0.05:
        problems.append(f"topic weights sum to {allocated:.2f} rather than 1.0")

    cap = effective_topic_share(len(blueprint.topic_weights), active)
    for name, share in blueprint.topic_weights.items():
        if share > cap + 0.05:
            problems.append(f"topic {name} takes {share:.0%} of the paper")

    difficulty_total = sum(blueprint.difficulty_distribution.values())
    if difficulty_total and difficulty_total != blueprint.question_count:
        problems.append(
            f"difficulty distribution sums to {difficulty_total}, "
            f"not {blueprint.question_count}"
        )

    if blueprint.duration_minutes is not None and blueprint.duration_minutes <= 0:
        problems.append("duration must be positive")

    if blueprint.marks_total <= 0:
        problems.append("total marks must be positive")

    if not blueprint.allowed_question_types:
        problems.append("no question types permitted")

    if problems:
        logger.info(
            "revision.blueprint_invalid",
            course_uuid=str(blueprint.course_uuid),
            problems=problems,
        )
    return problems


def shortfall(
    blueprint: MockExamBlueprint,
    valid_question_count: int,
    policy: RevisionPolicyConfig | None = None,
) -> tuple[bool, str]:
    """Whether generation produced too little to be worth sitting.

    The alternative - inventing the missing questions - is the failure every
    earlier phase exists to prevent. A short mock honestly labelled is a usable
    artefact; a full one with twelve fabricated questions is not.
    """
    active = policy or get_policy()
    requested = blueprint.question_count
    if not requested:
        return True, "no questions were requested"

    ratio = valid_question_count / requested
    if valid_question_count < active.mock.minimum_question_count:
        return True, (
            f"only {valid_question_count} questions passed the quality gate; "
            "the material cannot support a mock yet"
        )
    if ratio < active.mock.minimum_fulfilment:
        return True, (
            f"{valid_question_count} of {requested} questions could be built "
            "from the available material"
        )
    return False, ""
