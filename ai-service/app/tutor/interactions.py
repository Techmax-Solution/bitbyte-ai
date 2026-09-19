"""Authoring the questions."""

from __future__ import annotations

import structlog

from app.retrieval.search import SearchResult
from app.tutor.concepts import (
    ConceptPart,
    concept_parts,
    defining_sentence,
    distinctive_keys,
    slug,
    stems,
)
from app.tutor.evidence import TopicEvidence
from app.tutor.schemas import (
    ConfirmedTopicContext,
    ContentProvenance,
    Distractor,
    ExpectedElement,
    Hint,
    HintLevel,
    Interaction,
    InteractionType,
    LessonCitation,
    StepType,
)

logger = structlog.get_logger(__name__)

# More than a handful finds "confusions" with every term on the slide.
MAX_SIBLINGS = 3

# Defined somewhere, with enough words to be more than a passing mention.
MIN_SIBLING_WORDS = 8


# {topic} is the confirmed title, never a heading read out of a document.
_PROMPTS: dict[StepType, str] = {
    StepType.ACTIVATE: (
        "Before we start on {topic}: in your own words, what do you already "
        "know about {prior}?"
    ),
    StepType.RECALL: "From memory: what does {topic} do?",
    StepType.KNOWLEDGE_CHECK: "In one sentence, what does {topic} do?",
    StepType.PREDICTION: (
        "Before reading on: what do you think {topic} produces here, and why?"
    ),
    StepType.CLASSIFICATION: (
        "Using the rule from your materials, which of these is a case of "
        "{topic}, and which is not?"
    ),
    StepType.WORKED_PROBLEM: (
        "Work this through one step at a time. What is the first thing {topic} "
        "does here?"
    ),
    StepType.REFLECTION: (
        "What is now clear about {topic}, and what is still not?"
    ),
    StepType.MISCONCEPTION_REPAIR: (
        "Try again with that correction in mind: what does {topic} do?"
    ),
}


def _elements(parts: list[ConceptPart]) -> list[ExpectedElement]:
    """The rubric, as it travels on the wire."""
    return [
        ExpectedElement(
            label=part.label,
            accepted_terms=list(part.keys),
            required_terms=sorted(part.required),
            is_essential=part.is_essential,
        )
        for part in parts
    ]


def topic_parts(
    evidence: TopicEvidence, topic_title: str
) -> tuple[list[ConceptPart], str, SearchResult | None]:
    """The definition of the topic, as the sources state it."""
    for result in evidence.supporting:
        sentence = defining_sentence(result.text, topic_title)
        parts = concept_parts(sentence, exclude=topic_title)
        if parts:
            return parts, sentence, result
    return [], "", None


def _sibling_candidates(
    topic: ConfirmedTopicContext, evidence: TopicEvidence
) -> list[str]:
    """Concepts the student might answer with instead of this one."""
    topic_keys = stems(topic.title)
    seen: set[str] = set()
    candidates: list[str] = []

    for name in (
        *topic.important_concepts,
        *topic.prerequisite_topic_titles,
        *topic.blocks_topic_titles,
    ):
        cleaned = name.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen or stems(cleaned) == topic_keys:
            continue
        seen.add(key)
        candidates.append(cleaned)

    # The rest would be a comparison with nothing.
    supported = []
    for name in candidates:
        for result in evidence.supporting:
            sentence = defining_sentence(result.text, name, strict=True)
            if sentence and len(sentence.split()) >= MIN_SIBLING_WORDS:
                supported.append(name)
                break
    return supported[:MAX_SIBLINGS]


def build_distractors(
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    own_parts: list[ConceptPart],
    own_definition: str = "",
) -> list[Distractor]:
    """The neighbouring definitions an answer might match instead."""
    distractors: list[Distractor] = []
    topic_key = slug(topic.title)

    for name in _sibling_candidates(topic, evidence):
        for result in evidence.supporting:
            sentence = defining_sentence(result.text, name, strict=True)
            parts = concept_parts(sentence, exclude=name) if sentence else []
            if not parts:
                continue

            distinctive = distinctive_keys(parts, own_parts)
            if not distinctive:
                # Claiming the student confused them would be unfounded.
                continue

            distractors.append(
                Distractor(
                    misconception_code=f"confuses_{topic_key}_with_{slug(name)}",
                    concept_title=name,
                    description=(
                        f"The answer describes {name} rather than {topic.title}."
                    ),
                    sibling_elements=_elements(parts),
                    match_terms=sorted(distinctive),
                    exclude_terms=sorted(distinctive_keys(own_parts, parts)),
                    contrast=own_definition or sentence,
                    source_refs=[LessonCitation.from_search_result(result)],
                    confidence=round(
                        min(0.9, 0.5 + 0.1 * len(distinctive)), 2
                    ),
                )
            )
            break

    return distractors


def build_hints(
    definition: str,
    parts: list[ConceptPart],
    citation: LessonCitation | None,
    topic_title: str,
) -> list[Hint]:
    """Four rungs of help, each giving away a little more."""
    where = citation.locator if citation else "your course material"
    missing = parts[0].label if parts else topic_title
    words = definition.split()
    half = " ".join(words[: max(4, len(words) // 2)]) if words else ""

    hints = [
        Hint(
            level=HintLevel.DIRECTIONAL,
            text=f"Look again at {where}, where {topic_title} is described.",
            source_refs=[citation] if citation else [],
        ),
        Hint(
            level=HintLevel.STRONGER,
            text=(
                f"Your answer needs to say something about {missing}. "
                f"What does {topic_title} do about that?"
            ),
            source_refs=[citation] if citation else [],
        ),
    ]

    if half:
        hints.append(
            Hint(
                level=HintLevel.WORKED_STEP,
                text=f'Your materials begin: "{half}..." - finish the thought.',
                source_refs=[citation] if citation else [],
            )
        )
    if definition:
        hints.append(
            Hint(
                level=HintLevel.FULL_EXPLANATION,
                text=f'Your materials say: "{definition}"',
                source_refs=[citation] if citation else [],
            )
        )
    return hints


def build_interaction(
    step_type: StepType,
    interaction_type: InteractionType,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
) -> Interaction | None:
    """One question, with its rubric, hints and distractors."""
    parts, definition, result = topic_parts(evidence, topic.title)
    if not parts:
        logger.info(
            "tutor.interaction_skipped",
            reason="no_definition_in_sources",
            step_type=step_type.value,
        )
        return None

    citation = LessonCitation.from_search_result(result) if result else None
    prior = (
        topic.prerequisite_topic_titles[0]
        if topic.prerequisite_topic_titles
        else "this area"
    )
    prompt = _PROMPTS.get(step_type, _PROMPTS[StepType.KNOWLEDGE_CHECK]).format(
        topic=topic.title, prior=prior
    )

    # About what came before, so anything the student offers is useful.
    activation = step_type is StepType.ACTIVATE
    elements = [] if activation else _elements(parts)

    return Interaction(
        interaction_type=interaction_type,
        prompt=prompt,
        text_alternative=prompt,
        expected_concept=definition if not activation else "",
        expected_elements=elements,
        distractors=(
            []
            if activation
            else build_distractors(topic, evidence, parts, definition)
        ),
        hints=(
            []
            if activation
            else build_hints(definition, parts, citation, topic.title)
        ),
        is_low_stakes=True,
        source_refs=[citation] if citation else [],
        provenance=ContentProvenance.COURSE_SOURCE,
    )
