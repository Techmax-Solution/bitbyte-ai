"""Authoring the questions.

Turning a source passage into something the student has to answer, together
with everything needed to mark the answer fairly: what counts as right, what a
near miss looks like, and four rungs of help.

All of it is authored at once, from the same evidence, and travels with the
question. That matters for three separate reasons.

**Fairness.** An answer marked against a rubric reconstructed afterwards is an
answer marked against a question nobody asked.

**Cost.** A hint produced by a fresh model call costs a request per rung, and
the rungs can contradict each other. Authored rungs escalate predictably and
cost nothing.

**Honesty.** The hints quote the lecturer's own sentence, progressively. The
last rung is the source's definition with its citation, so even the full
reveal is the course's answer rather than the model's.

Misconception distractors are authored comparatively. For each neighbouring
concept the same material defines, the sibling's definition is stored beside
this one, and detection later asks which definition the student's answer fits
better. A keyword rule would call any mention of "matching rows" a confusion
with INNER JOIN; the comparison only fires when the answer genuinely describes
the other thing.
"""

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

# Sibling concepts considered for misconception detection. More than a handful
# and the comparison starts finding "confusions" with every term on the slide.
MAX_SIBLINGS = 3

# A sibling has to be defined somewhere in the retrieved material, with enough
# words to be a definition rather than a passing mention.
MIN_SIBLING_WORDS = 8


# How each interactive step phrases its question. `{topic}` is the confirmed
# topic title, never a heading read out of a document.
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
    """The definition of the topic, as the sources state it.

    Returns the parts, the sentence they came from, and the result that
    sentence was found in, so every hint and every citation points at a real
    page rather than at a paraphrase of one.
    """
    for result in evidence.supporting:
        sentence = defining_sentence(result.text, topic_title)
        parts = concept_parts(sentence, exclude=topic_title)
        if parts:
            return parts, sentence, result
    return [], "", None


def _sibling_candidates(
    topic: ConfirmedTopicContext, evidence: TopicEvidence
) -> list[str]:
    """Concepts the student might answer with instead of this one.

    Drawn from the confirmed course map - concepts, prerequisites and what this
    topic leads to - rather than from arbitrary phrases in the document. The
    map is the student's own confirmed structure, so a "confusion" named from
    it is a confusion between two things they are actually studying.
    """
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

    # Only siblings the retrieved material actually defines can be compared
    # against; the rest would be a comparison with nothing.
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
    """The neighbouring definitions an answer might match instead.

    Each carries the sibling's definition, used for detection, and the
    *topic's* definition, used for repair. The direction matters: a student who
    has just described INNER JOIN when asked about LEFT JOIN needs to be told
    what LEFT JOIN does, not to have INNER JOIN explained back to them. Both
    sentences come from the uploaded material.

    Nothing here invents a psychological label. The code says which two course
    concepts were swapped, and that is all it claims.
    """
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
                # Two definitions sharing every word cannot be told apart, so
                # claiming the student confused them would be unfounded.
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
    """Four rungs of help, each giving away a little more.

    The escalation is what keeps this a tutor rather than an answer key. Rung
    one points at the page; rung two names the idea that is missing; rung three
    shows the first half of the lecturer's sentence; rung four shows all of it.
    A student who needs rung four gets it, and the record says they needed it.
    """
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
    """One question, with its rubric, hints and distractors.

    Returns None when the material does not define the topic well enough to
    mark an answer against. A question whose answer cannot be judged is worse
    than no question: the student writes something thoughtful and is told
    nothing useful about it.
    """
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

    # An activation question is about what came before, so it is not marked
    # against this topic's definition. Anything the student offers is useful.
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
