"""Judging an answer."""

from __future__ import annotations

from uuid import UUID

import structlog

from app.tutor.concepts import ConceptPart, is_non_answer, stem, stems
from app.tutor.policy import PedagogyPolicy, get_policy
from app.tutor.schemas import (
    CorrectnessState,
    Distractor,
    ExpectedElement,
    HintLevel,
    Interaction,
    MisconceptionObservation,
    StudentAnswerEvaluation,
)

logger = structlog.get_logger(__name__)

# A fragment rather than a wrong claim; asking for more is fairer.
MIN_JUDGEABLE_TERMS = 2

# Below this it is a vaguely related answer, not a confusion.
MIN_SIBLING_FIT = 0.6


def _as_part(element: ExpectedElement) -> ConceptPart:
    """Read a wire rubric back into something matchable."""
    return ConceptPart(
        label=element.label,
        terms=tuple(element.accepted_terms),
        keys=frozenset(element.accepted_terms),
        required=frozenset(element.required_terms),
        is_essential=element.is_essential,
    )


def _matched(
    elements: list[ExpectedElement], answer_keys: set[str]
) -> tuple[list[ExpectedElement], list[ExpectedElement]]:
    hit: list[ExpectedElement] = []
    missed: list[ExpectedElement] = []
    for element in elements:
        if _as_part(element).matches(answer_keys):
            hit.append(element)
        else:
            missed.append(element)
    return hit, missed


def _fit(elements: list[ExpectedElement], answer_keys: set[str]) -> float:
    if not elements:
        return 0.0
    hit, _ = _matched(elements, answer_keys)
    return len(hit) / len(elements)


def detect_misconception(
    interaction: Interaction,
    answer: str,
    own_fit: float,
    topic_uuid: UUID | None,
    policy: PedagogyPolicy,
) -> MisconceptionObservation | None:
    """Whether this answer describes a neighbouring concept instead."""
    answer_keys = stems(answer)
    best: tuple[float, Distractor] | None = None

    for distractor in interaction.distractors:
        fit = _fit(distractor.sibling_elements, answer_keys)
        if fit < MIN_SIBLING_FIT or fit <= own_fit:
            continue
        if best is None or fit > best[0]:
            best = (fit, distractor)

    if best is None:
        return None

    fit, distractor = best
    # A narrow win is reported at the distractor's own floor.
    confidence = round(min(0.95, distractor.confidence * (0.5 + fit / 2)), 2)
    if confidence < policy.hints.minimum_misconception_confidence:
        return None

    return MisconceptionObservation(
        misconception_code=distractor.misconception_code,
        topic_uuid=topic_uuid,
        description=distractor.description,
        confidence=confidence,
        source_basis=list(distractor.source_refs),
        detected_from_response=True,
        contrast=distractor.contrast,
    )


def _feedback(
    state: CorrectnessState,
    correct_parts: list[str],
    missing_parts: list[str],
    misconception: MisconceptionObservation | None,
) -> tuple[str, str]:
    """What to say, and what to ask next."""
    if state is CorrectnessState.NOT_ANSWERED:
        return (
            "No answer yet - have a go, even a rough one. There is no penalty "
            "for getting it wrong here.",
            "",
        )

    if state is CorrectnessState.UNCLEAR:
        return (
            "I could not tell from that whether you have it. Say a little more "
            "about what it does.",
            "Try putting it in one full sentence.",
        )

    if state is CorrectnessState.CORRECT:
        if correct_parts:
            return (
                f"That is right - you have {correct_parts[0]}.",
                "",
            )
        return ("That is right.", "")

    if state is CorrectnessState.PARTIALLY_CORRECT:
        have = correct_parts[0] if correct_parts else "part of it"
        need = missing_parts[0] if missing_parts else "the rest of it"
        return (
            f"Your answer has the right idea about {have}. One part is still "
            f"missing: {need}.",
            f"What does it do about {need}?",
        )

    if misconception is not None:
        # Without the contrast the student knows only that they were wrong.
        correction = misconception.description
        if misconception.contrast:
            correction = f"{correction} {misconception.contrast}"
        return correction, "Try that again with the difference in mind."

    need = missing_parts[0] if missing_parts else "what it does"
    return (
        f"Not quite. The part to focus on is {need}.",
        f"What does it do about {need}?",
    )


def evaluate_answer(
    answer: str,
    interaction: Interaction,
    step_uuid: UUID,
    attempt: int = 1,
    hint_level: HintLevel = HintLevel.NONE,
    topic_uuid: UUID | None = None,
    policy: PedagogyPolicy | None = None,
) -> StudentAnswerEvaluation:
    """Mark one answer against the rubric the question was authored with."""
    active = policy or get_policy()
    text = (answer or "").strip()

    base = {
        "step_uuid": step_uuid,
        "interaction_uuid": interaction.uuid,
        "attempt": attempt,
        "hint_level": hint_level,
        "source_refs": list(interaction.source_refs),
    }

    if not text or is_non_answer(text):
        feedback, follow_up = _feedback(CorrectnessState.NOT_ANSWERED, [], [], None)
        return StudentAnswerEvaluation(
            correctness_state=CorrectnessState.NOT_ANSWERED,
            feedback=feedback,
            hint_recommended=True,
            retry_recommended=True,
            confidence=1.0,
            follow_up_prompt=follow_up,
            **base,
        )

    # An activation question asks what they already know, so any answer is useful.
    # Recorded as given, contributing no evidence.
    if not interaction.expected_elements:
        return StudentAnswerEvaluation(
            correctness_state=CorrectnessState.CORRECT,
            feedback="Thanks - that gives us a starting point.",
            confidence=0.0,
            evaluator="unmarked",
            **base,
        )

    answer_keys = stems(text)
    normalised = " ".join(text.lower().split())
    if any(
        variant and variant.lower() in normalised
        for variant in interaction.acceptable_variants
    ):
        return StudentAnswerEvaluation(
            correctness_state=CorrectnessState.CORRECT,
            feedback="That is right.",
            correct_parts=[e.label for e in interaction.expected_elements],
            confidence=0.9,
            **base,
        )

    hit, missed = _matched(interaction.expected_elements, answer_keys)
    essential = interaction.essential_elements
    essential_missed = [e for e in missed if e.is_essential]
    own_fit = _fit(interaction.expected_elements, answer_keys)

    misconception = detect_misconception(
        interaction, text, own_fit, topic_uuid, active
    )

    if misconception is not None and essential_missed:
        feedback, follow_up = _feedback(
            CorrectnessState.INCORRECT,
            [e.label for e in hit],
            [e.label for e in essential_missed],
            misconception,
        )
        return StudentAnswerEvaluation(
            correctness_state=CorrectnessState.INCORRECT,
            feedback=feedback,
            correct_parts=[e.label for e in hit],
            missing_parts=[e.label for e in essential_missed],
            misconceptions=[misconception],
            hint_recommended=True,
            retry_recommended=True,
            confidence=misconception.confidence,
            follow_up_prompt=follow_up,
            **base,
        )

    if essential and not essential_missed:
        state = CorrectnessState.CORRECT
    elif hit:
        state = CorrectnessState.PARTIALLY_CORRECT
    elif len([t for t in answer_keys if stem(t)]) < MIN_JUDGEABLE_TERMS:
        state = CorrectnessState.UNCLEAR
    else:
        state = CorrectnessState.INCORRECT

    correct_parts = [e.label for e in hit]
    missing_parts = [e.label for e in (essential_missed or missed)]
    feedback, follow_up = _feedback(state, correct_parts, missing_parts, None)

    evaluation = StudentAnswerEvaluation(
        correctness_state=state,
        feedback=feedback,
        correct_parts=correct_parts,
        missing_parts=missing_parts if state is not CorrectnessState.CORRECT else [],
        misconceptions=[misconception] if misconception else [],
        hint_recommended=state
        in {
            CorrectnessState.INCORRECT,
            CorrectnessState.PARTIALLY_CORRECT,
            CorrectnessState.UNCLEAR,
        },
        retry_recommended=state is not CorrectnessState.CORRECT,
        # All of the rubric or none is a clear call; halfway is where a rubric is
        # least able to tell understanding from vocabulary.
        confidence=round(0.5 + abs(own_fit - 0.5), 2),
        follow_up_prompt=follow_up if state is not CorrectnessState.CORRECT else "",
        **base,
    )

    logger.info(
        "tutor.answer_evaluated",
        step_uuid=str(step_uuid),
        correctness=state.value,
        attempt=attempt,
        hint_level=int(hint_level),
        matched=len(hit),
        total=len(interaction.expected_elements),
        misconceptions=[m.misconception_code for m in evaluation.misconceptions],
    )
    return evaluation
