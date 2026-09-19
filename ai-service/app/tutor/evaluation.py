"""Judging an answer.

Five outcomes, not two.

Reducing everything to right or wrong throws away the most useful thing a tutor
can know. A student who answers "it joins two tables" has genuinely understood
something, and telling them they are wrong restarts them from nothing; telling
them what they have and asking one focused question about the rest takes thirty
seconds and moves them. That is the whole difference between marking and
teaching, and it is why PARTIALLY_CORRECT is a first-class state here.

The marking is done against the rubric authored with the question, from the
lecturer's own sentence. No model is called. That has a cost - a student who
answers entirely in vocabulary the source never uses will be asked to say more
rather than marked correct - and the cost is deliberately paid in that
direction. UNCLEAR costs the student a sentence; a confident wrong mark costs
them their trust in everything else the product tells them.

Misconception detection is comparative. The question is not "does this answer
contain a suspicious word" but "does this answer describe a *different* concept
from the same course material better than it describes this one". That is a
claim the sources can actually support, and it is narrow enough that it stays
quiet when someone is simply wrong rather than specifically confused.
"""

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

# An answer shorter than this with nothing matching is more likely to be a
# fragment than a wrong claim, and asking for more is fairer than marking it.
MIN_JUDGEABLE_TERMS = 2

# A neighbouring concept has to fit this well before the difference is called a
# confusion rather than a vaguely related answer.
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
    """Whether this answer describes a neighbouring concept instead.

    Only the best-fitting neighbour is reported, and only when it fits clearly
    better than the topic being taught. Naming two confusions at once tells the
    student nothing they can act on, and naming one on a thin margin is a guess.
    """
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
    # The clearer the gap between the two definitions, the more confident the
    # observation. A narrow win is reported at the distractor's own floor.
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
    """What to say, and what to ask next.

    Specific about the answer, never about the student. "Your answer has the
    right idea about matching rows" is useful; "you clearly don't understand
    this" is not feedback, it is a verdict on a person.
    """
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
        # Name the confusion, then state the correct idea in the source's own
        # words. Naming it without the contrast leaves the student knowing only
        # that they were wrong.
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

    # A step with no rubric is not a step that marks anything - an activation
    # question asks what the student already knows, and any answer to that is a
    # useful answer. It is recorded as given and contributes no evidence.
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
        # How sure the judgement itself is. An answer matching all of the
        # rubric or none of it is a clear call; one sitting halfway is the case
        # where a rubric is least able to tell understanding from vocabulary.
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
