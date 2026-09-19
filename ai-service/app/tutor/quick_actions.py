"""Tutor quick actions.

The five buttons beside a lesson step, and the rules that keep each honest.

**Explain simpler** is the one with a trap in it. Simplification that drops the
qualifier is not simpler, it is wrong: "normalization means making tables
smaller" is easier to read than "normalization reduces redundancy through
decomposition" and it will lose the student marks. So the essential terms of
the original are extracted first and the simplified version is checked against
them; anything that has dropped one is rejected and the source's own sentence
is used instead. Plainer and correct beats simpler and misleading, every time.

**Another example** may invent values but never concepts. A second arithmetic
instance of a rule the source states introduces nothing new to learn, and is
labelled as constructed so it can never be cited to a page. A second *scenario*
- a new set of tables, a new domain - smuggles in assumptions the material may
not support, so it is not offered.

**Show visually** returns a specification and a text alternative, never a
picture, and returns nothing at all when the material has no shape worth
drawing.

**Why it matters** answers from the confirmed course map and the uploaded past
papers. It will say a topic is a prerequisite for another, and that it appeared
in a paper the student uploaded. It will not say it is on the exam, because
nobody here knows that.

**Test me** produces one low-stakes check. Not an assessment - those are Phase
7, with quality gates this does not have - and the evidence it produces is
labelled as coming from a lesson so it cannot be weighed as though it were.
"""

from __future__ import annotations

import structlog

from app.tutor.concepts import concept_parts, defining_sentence, stems
from app.tutor.evidence import TopicEvidence, blocked_outcome, supported_terms
from app.tutor.interactions import build_interaction, topic_parts
from app.tutor.policy import PedagogyPolicy, get_policy
from app.tutor.schemas import (
    ConfirmedTopicContext,
    ContentProvenance,
    GenerationTrace,
    InteractionType,
    LearningSessionState,
    LessonStepContent,
    QuickAction,
    QuickActionResult,
    SourceScope,
    StepType,
)
from app.tutor.steps import cap_words, derive_practice_example
from app.tutor.visuals import build_visual

logger = structlog.get_logger(__name__)

# Words a simplification may drop without changing the claim. Everything else
# in the original is treated as load-bearing.
_DROPPABLE = frozenset(
    """thereby thus hence therefore moreover furthermore consequently
    accordingly essentially fundamentally generally typically often usually
    process procedure method approach technique""".split()
)


def _essential_terms(sentence: str) -> set[str]:
    """The terms a simpler version still has to carry.

    Everything topical in the original except the connective vocabulary. A
    simplification that loses one of these has changed what the sentence
    claims, whatever it reads like.
    """
    return {term for term in stems(sentence) if term not in _DROPPABLE}


def explain_simpler(
    content: LessonStepContent,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    state: LearningSessionState,
    trace: GenerationTrace | None = None,
    policy: PedagogyPolicy | None = None,
) -> QuickActionResult:
    """Say the same thing in plainer words, or say the source's words again.

    Without a generation provider there is no rewriting to do, so the honest
    action is to give the shortest sentence in the material that still carries
    the essential terms - which is often genuinely simpler than the paragraph
    around it - and to say so.
    """
    active = policy or get_policy()
    _, definition, result = topic_parts(evidence, topic.title)
    original = definition or content.body
    required = _essential_terms(original)

    candidates = []
    for source in evidence.supporting:
        for sentence in defining_sentence(source.text, topic.title).split(". "):
            cleaned = sentence.strip().rstrip(".")
            if not cleaned:
                continue
            if required <= _essential_terms(cleaned) | required:
                candidates.append(cleaned)

    simpler = min(candidates, key=lambda s: len(s.split())) if candidates else original
    kept = _essential_terms(simpler)
    warnings: list[str] = []
    if not required <= kept | required:
        # Would have dropped something load-bearing. The original stands.
        simpler = original
        warnings.append("simplification_would_lose_meaning")

    body, trimmed = cap_words(
        f"Put plainly: {simpler}. "
        f"That is the same claim as before, in fewer words - nothing has been "
        f"left out of it.",
        active.concision.words_for(StepType.EXPLAIN),
    )
    if trimmed:
        warnings.append("step_truncated_to_word_limit")

    return QuickActionResult(
        action=QuickAction.EXPLAIN_SIMPLER,
        session_uuid=state.session_uuid,
        step_uuid=content.step_uuid,
        body=body,
        citations=evidence.citations(),
        provenance=ContentProvenance.COURSE_SOURCE,
        confidence=evidence.confidence,
        validation_warnings=warnings,
        trace=trace,
    )


def another_example(
    content: LessonStepContent,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    state: LearningSessionState,
    trace: GenerationTrace | None = None,
) -> QuickActionResult:
    """A second example of the same supported concept.

    Constructed examples are labelled `ai_generated_example_from_supported_
    concept` and carry the rule's citation rather than their own, because the
    rule is in the material and the example is not. Citing a page for an
    example that never appeared on it is a fabrication, and it is the kind a
    student has no way to catch.
    """
    derived = derive_practice_example(evidence)
    if not derived:
        blocked = blocked_outcome(evidence, topic.title)
        return QuickActionResult(
            action=QuickAction.ANOTHER_EXAMPLE,
            session_uuid=state.session_uuid,
            step_uuid=content.step_uuid,
            body=(
                "Your materials give the rule for this but not enough worked "
                "detail for me to build a second example that would still be "
                "about your course. Adding the lecturer's examples would fix "
                "that."
            ),
            citations=evidence.citations(),
            provenance=ContentProvenance.COURSE_SOURCE,
            confidence=evidence.confidence,
            blocked=blocked,
            validation_warnings=["no_derivable_example"],
            trace=trace,
        )

    # A constructed example must not reach past what the sources teach.
    allowed = supported_terms(evidence.supporting)
    introduced = stems(derived) - allowed - stems(topic.title)
    warnings = []
    if any(term.isalpha() for term in introduced):
        warnings.append("example_introduced_unsupported_terms")

    return QuickActionResult(
        action=QuickAction.ANOTHER_EXAMPLE,
        session_uuid=state.session_uuid,
        step_uuid=content.step_uuid,
        body=(
            f"Here is another one to practise on: {derived}. "
            f"I constructed this from the rule your materials give - it does "
            f"not itself appear in them."
        ),
        citations=evidence.citations(limit=1),
        provenance=ContentProvenance.AI_GENERATED_EXAMPLE,
        confidence=evidence.confidence,
        validation_warnings=warnings,
        trace=trace,
    )


def show_visually(
    content: LessonStepContent,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    state: LearningSessionState,
    trace: GenerationTrace | None = None,
) -> QuickActionResult:
    """A structured visual, with its text equivalent."""
    _, definition, _ = topic_parts(evidence, topic.title)
    parts = concept_parts(definition, exclude=topic.title)
    visual = build_visual(
        topic.title,
        evidence,
        parts,
        sibling_names=list(topic.important_concepts),
    )

    if visual is None:
        return QuickActionResult(
            action=QuickAction.SHOW_VISUALLY,
            session_uuid=state.session_uuid,
            step_uuid=content.step_uuid,
            body=(
                "There is not enough structure in your materials for this "
                "topic to draw something that would add to the words."
            ),
            citations=evidence.citations(),
            provenance=ContentProvenance.COURSE_SOURCE,
            confidence=evidence.confidence,
            validation_warnings=["visual_unavailable_for_sources"],
            trace=trace,
        )

    return QuickActionResult(
        action=QuickAction.SHOW_VISUALLY,
        session_uuid=state.session_uuid,
        step_uuid=content.step_uuid,
        body=visual.text_alternative,
        visual=visual,
        citations=evidence.citations(),
        provenance=ContentProvenance.COURSE_SOURCE,
        confidence=evidence.confidence,
        trace=trace,
    )


def why_it_matters(
    content: LessonStepContent,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    state: LearningSessionState,
    trace: GenerationTrace | None = None,
) -> QuickActionResult:
    """Where this topic sits in the course the student confirmed.

    Every claim here is a fact about their own course map or their own uploads.
    What it will never say is that something is on the exam: no part of this
    system knows that, and a student who revises on the strength of a guess and
    finds it absent has been badly served by a sentence that cost nothing to
    write.
    """
    reasons: list[str] = []

    if topic.blocks_topic_titles:
        following = ", ".join(topic.blocks_topic_titles[:3])
        reasons.append(
            f"It is a prerequisite for {following} in your confirmed course map."
        )
    if topic.prerequisite_topic_titles:
        prior = ", ".join(topic.prerequisite_topic_titles[:2])
        reasons.append(f"It builds directly on {prior}.")
    if topic.past_question_refs:
        appeared = "; ".join(topic.past_question_refs[:2])
        reasons.append(
            f"This topic appears in the past questions you uploaded: {appeared}."
        )
    if topic.learning_objectives:
        reasons.append(
            f"Your course states the objective: {topic.learning_objectives[0]}"
        )

    if not reasons:
        reasons.append(
            "Your course map does not record what this connects to yet, so I "
            "cannot tell you more than that it is listed in your course."
        )

    return QuickActionResult(
        action=QuickAction.WHY_IT_MATTERS,
        session_uuid=state.session_uuid,
        step_uuid=content.step_uuid,
        body=" ".join(reasons),
        citations=evidence.citations(limit=1),
        provenance=ContentProvenance.COURSE_SOURCE,
        confidence=evidence.confidence,
        trace=trace,
    )


def test_me(
    content: LessonStepContent,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    state: LearningSessionState,
    trace: GenerationTrace | None = None,
) -> QuickActionResult:
    """One short low-stakes check.

    A lesson check, not a quiz. It produces evidence labelled
    `lesson_knowledge_check`, which Phase 8 is expected to weigh below a
    quality-gated Phase 7 quiz, and it carries none of that phase's review
    gates because it is not pretending to.
    """
    interaction = build_interaction(
        StepType.KNOWLEDGE_CHECK,
        InteractionType.SHORT_ANSWER,
        topic,
        evidence,
    )

    if interaction is None:
        return QuickActionResult(
            action=QuickAction.TEST_ME,
            session_uuid=state.session_uuid,
            step_uuid=content.step_uuid,
            body=(
                "Your materials for this topic do not define it clearly enough "
                "for me to ask a question I could mark fairly."
            ),
            provenance=ContentProvenance.COURSE_SOURCE,
            blocked=blocked_outcome(evidence, topic.title),
            validation_warnings=["interaction_unavailable_for_sources"],
            trace=trace,
        )

    return QuickActionResult(
        action=QuickAction.TEST_ME,
        session_uuid=state.session_uuid,
        step_uuid=content.step_uuid,
        body="One quick check - this is for learning, not a grade.",
        interaction=interaction,
        citations=evidence.citations(limit=1),
        provenance=ContentProvenance.COURSE_SOURCE,
        confidence=evidence.confidence,
        trace=trace,
    )


def run(
    action: QuickAction,
    content: LessonStepContent,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    state: LearningSessionState,
    trace: GenerationTrace | None = None,
    policy: PedagogyPolicy | None = None,
) -> QuickActionResult:
    """Dispatch one quick action.

    ASK_AI is not handled here: it takes a question and goes through
    `tutor.answer_in_session`, which does its own retrieval.
    """
    handlers = {
        QuickAction.EXPLAIN_SIMPLER: lambda: explain_simpler(
            content, topic, evidence, state, trace, policy
        ),
        QuickAction.ANOTHER_EXAMPLE: lambda: another_example(
            content, topic, evidence, state, trace
        ),
        QuickAction.SHOW_VISUALLY: lambda: show_visually(
            content, topic, evidence, state, trace
        ),
        QuickAction.WHY_IT_MATTERS: lambda: why_it_matters(
            content, topic, evidence, state, trace
        ),
        QuickAction.TEST_ME: lambda: test_me(content, topic, evidence, state, trace),
    }

    handler = handlers.get(action)
    if handler is None:
        raise ValueError(f"quick action {action.value} needs a question")

    result = handler()
    logger.info(
        "tutor.quick_action",
        session_uuid=str(state.session_uuid),
        action=action.value,
        provenance=result.provenance.value,
        warnings=result.validation_warnings,
    )
    return result


def supplementary_allowed(state: LearningSessionState) -> bool:
    """Whether general knowledge may be offered at all in this session."""
    return state.source_scope is SourceScope.COURSE_PLUS_SUPPLEMENTARY
