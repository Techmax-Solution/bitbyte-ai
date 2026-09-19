"""Lesson planning."""

from __future__ import annotations

from datetime import UTC, datetime

import structlog

from app.tutor.evidence import TopicEvidence
from app.tutor.policy import PedagogyPolicy, SessionTemplate, get_policy
from app.tutor.schemas import (
    ConfirmedTopicContext,
    InteractionType,
    LearningSessionPlan,
    LessonStep,
    SessionStartRequest,
    SessionType,
    StepType,
)

logger = structlog.get_logger(__name__)


# Chosen by what the step is for: a prediction asking for a definition is not one.
_STEP_INTERACTIONS: dict[StepType, InteractionType] = {
    StepType.ACTIVATE: InteractionType.SHORT_ANSWER,
    StepType.PREDICTION: InteractionType.PREDICTION,
    StepType.RECALL: InteractionType.SHORT_ANSWER,
    StepType.CLASSIFICATION: InteractionType.CLASSIFICATION,
    StepType.WORKED_PROBLEM: InteractionType.CALCULATION,
    StepType.REFLECTION: InteractionType.EXPLAIN_REASONING,
    StepType.KNOWLEDGE_CHECK: InteractionType.SHORT_ANSWER,
    StepType.MISCONCEPTION_REPAIR: InteractionType.SHORT_ANSWER,
}

# Ordered by what a lesson loses least by losing. Interactions go last,
# because a lesson without one is a document.
_TRIM_ORDER: tuple[StepType, ...] = (
    StepType.SUMMARY,
    StepType.DIAGRAM,
    StepType.REFLECTION,
    StepType.CLASSIFICATION,
    StepType.ACTIVATE,
    StepType.PREDICTION,
    StepType.EXAMPLE,
    StepType.RECALL,
)

# Every one asks something of the student: that is what more time buys.
_EXPANSION_ORDER: tuple[StepType, ...] = (
    StepType.EXAMPLE,
    StepType.EXPLAIN,
    StepType.PREDICTION,
    StepType.CLASSIFICATION,
    StepType.RECALL,
)

# One line, so the plan is readable without the generated content.
_STEP_OBJECTIVES: dict[StepType, str] = {
    StepType.ACTIVATE: "Recall what {topic} builds on.",
    StepType.GOAL: "Know what you should be able to do by the end.",
    StepType.EXPLAIN: "Understand one core idea in {topic}.",
    StepType.EXAMPLE: "See {topic} applied to a concrete case.",
    StepType.DIAGRAM: "See the structure of {topic} laid out.",
    StepType.PREDICTION: "Predict what {topic} produces before seeing it.",
    StepType.RECALL: "Retrieve {topic} from memory rather than recognise it.",
    StepType.CLASSIFICATION: "Sort cases using the rule from {topic}.",
    StepType.WORKED_PROBLEM: "Work a {topic} problem one step at a time.",
    StepType.REFLECTION: "Say what is now clear and what is not.",
    StepType.KNOWLEDGE_CHECK: "Check what stuck from {topic}.",
    StepType.MISCONCEPTION_REPAIR: "Correct one specific confusion about {topic}.",
    StepType.SUMMARY: "Consolidate what {topic} covered.",
    StepType.CLOSE: "Close out and see what comes next.",
}


# Each names the confirmed topic. None reaches beyond it: an objective the
# material cannot support is a promise the lesson breaks.
_DERIVED_OBJECTIVES: dict[SessionType, str] = {
    SessionType.LEARN_NEW_TOPIC: (
        "Explain what {topic} does and work out its result on a short example."
    ),
    SessionType.PREREQUISITE_REVIEW: (
        "Rebuild the parts of {topic} that the next topic depends on."
    ),
    SessionType.REVIEW_TOPIC: (
        "Recall the key points of {topic} and apply them to a short example."
    ),
    SessionType.MISCONCEPTION_REPAIR: (
        "Correct the specific misunderstanding about {topic} and check the "
        "correction holds."
    ),
    SessionType.EXPLAIN_CONCEPT: "Explain {topic} in your own words.",
    SessionType.GUIDED_PROBLEM: "Work through a {topic} problem step by step.",
}


def derive_objective(
    topic: ConfirmedTopicContext, session_type: SessionType
) -> tuple[str, bool]:
    """The one thing this session is for, and whether it was inferred."""
    stated = next((o.strip() for o in topic.learning_objectives if o.strip()), "")
    if stated:
        return stated, False

    template = _DERIVED_OBJECTIVES.get(
        session_type, _DERIVED_OBJECTIVES[SessionType.LEARN_NEW_TOPIC]
    )
    return template.format(topic=topic.title), True


def _make_step(
    step_type: StepType,
    sequence: int,
    topic_title: str,
    policy: PedagogyPolicy,
    template: SessionTemplate,
) -> LessonStep:
    interactive = step_type in template.interaction_steps
    objective = _STEP_OBJECTIVES.get(step_type, "").format(topic=topic_title)
    return LessonStep(
        step_type=step_type,
        sequence=sequence,
        objective=objective,
        estimated_minutes=policy.timing.minutes_for(step_type),
        interaction_required=interactive,
        interaction_type=_STEP_INTERACTIONS.get(step_type) if interactive else None,
        branching_options=(
            ["hint", "misconception_repair", "simpler_example"] if interactive else []
        ),
    )


def _concept_budget(topic: ConfirmedTopicContext, evidence: TopicEvidence) -> int:
    """How many distinct ideas the material can actually carry."""
    named = len([c for c in topic.important_concepts if c.strip()])
    sourced = len(evidence.supporting)
    return max(1, min(max(named, sourced), 4))


def _fit(
    types: list[StepType],
    budget_minutes: int,
    template: SessionTemplate,
    policy: PedagogyPolicy,
    concept_budget: int,
) -> tuple[list[StepType], list[str]]:
    """Trim or expand a template to the minutes available."""
    warnings: list[str] = []
    timing = policy.timing

    def total(sequence: list[StepType]) -> int:
        return sum(timing.minutes_for(t) for t in sequence)

    chosen = list(types)

    # Non-essentials in a fixed order, duplicates before the first of that type.
    for candidate in _TRIM_ORDER:
        while total(chosen) > budget_minutes and candidate in chosen:
            if candidate in template.essential and chosen.count(candidate) == 1:
                break
            chosen.reverse()
            chosen.remove(candidate)
            chosen.reverse()
            warnings.append(f"trimmed:{candidate.value}")

    if total(chosen) > budget_minutes:
        # Better to say the session may run long than to drop a goal or a check.
        warnings.append("minimum_sequence_exceeds_budget")
        return chosen, warnings

    # Capped by the ideas the material holds, so a long slot stays short not padded.
    added_per_type: dict[StepType, int] = {}
    for candidate in _EXPANSION_ORDER:
        while True:
            already = chosen.count(candidate) + added_per_type.get(candidate, 0)
            if already >= concept_budget:
                break
            if total(chosen) + timing.minutes_for(candidate) > budget_minutes:
                break
            # So a second explanation follows the first, not the summary.
            anchor = _last_index(chosen, candidate)
            chosen.insert(anchor + 1, candidate)
            added_per_type[candidate] = added_per_type.get(candidate, 0) + 1

    return chosen, warnings


def _last_index(sequence: list[StepType], step_type: StepType) -> int:
    for position in range(len(sequence) - 1, -1, -1):
        if sequence[position] is step_type:
            return position
    # Not present: place it before the closing steps rather than at the end.
    for position, existing in enumerate(sequence):
        if existing in {StepType.SUMMARY, StepType.CLOSE}:
            return position - 1
    return len(sequence) - 1


def plan_lesson(
    request: SessionStartRequest,
    evidence: TopicEvidence,
    policy: PedagogyPolicy | None = None,
) -> LearningSessionPlan:
    """Build the step sequence for one mission activity."""
    active = policy or get_policy()
    template = active.template(request.session_type)
    topic = request.topic

    budget = max(
        active.timing.minimum_session_minutes,
        min(request.activity.estimated_minutes, active.timing.maximum_session_minutes),
    )
    warnings: list[str] = []
    if request.activity.estimated_minutes > active.timing.maximum_session_minutes:
        warnings.append("activity_longer_than_one_session")

    objective, inferred = derive_objective(topic, request.session_type)
    types, fit_warnings = _fit(
        list(template.steps),
        budget,
        template,
        active,
        _concept_budget(topic, evidence),
    )
    warnings.extend(fit_warnings)

    steps = [
        _make_step(step_type, sequence, topic.title, active, template)
        for sequence, step_type in enumerate(types, start=1)
    ]

    plan = LearningSessionPlan(
        session_uuid=request.session_uuid,
        course_uuid=request.course_uuid,
        topic_uuid=topic.topic_uuid,
        session_type=request.session_type,
        learning_objective=objective,
        learning_objective_is_ai_inferred=inferred,
        estimated_minutes=sum(s.estimated_minutes for s in steps),
        source_scope=request.source_scope,
        coverage_status=topic.coverage_status,
        support_status=evidence.support_status.value,
        steps=steps,
        generated_from_course_map_version=topic.course_map_version,
        source_snapshot=evidence.source_snapshot,
        retrieval_trace_id=evidence.trace_id,
        created_at=datetime.now(UTC),
    )

    logger.info(
        "tutor.lesson_planned",
        session_uuid=str(request.session_uuid),
        session_type=request.session_type.value,
        budget_minutes=budget,
        planned_minutes=plan.planned_minutes,
        steps=len(steps),
        interactions=plan.interaction_count,
        warnings=warnings,
    )
    return plan


def plan_warnings(plan: LearningSessionPlan, budget_minutes: int) -> list[str]:
    """Problems with a plan worth reporting to the caller."""
    warnings: list[str] = []
    if plan.planned_minutes > budget_minutes:
        warnings.append("plan_exceeds_activity_budget")
    if plan.interaction_count == 0:
        warnings.append("plan_has_no_interaction")
    if plan.learning_objective_is_ai_inferred:
        warnings.append("objective_inferred_from_topic")
    return warnings
