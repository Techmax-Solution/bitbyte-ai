"""Generating one lesson step.

The words the student actually reads, for one step, built from the evidence the
gate already approved.

Two paths produce them and both end grounded.

**Without a generation provider** - the default, and the state the service is
in today - content is composed extractively. The explanation quotes the
lecturer's sentence; the example is the source's example; the summary lists
what was covered. Every word came from a document, so grounding holds by
construction rather than by tuning, and the whole phase is testable before any
model is wired in. It reads plainer than a model would write it. It is never
wrong about the course.

**With a provider**, generated text is validated against the sources it claims
to cite before anybody sees it. A claim citing a source index that was never
retrieved is a fabricated reference; a passage citing nothing at all is
ungrounded prose wearing the appearance of a sourced answer. Either one means
the generated text is discarded and the extractive composition is used instead,
with a warning recorded. Falling back is not a degradation to apologise for -
it is the only outcome that keeps the promise the product makes.

Three things are enforced on every step regardless of path:

- **Concision.** A step explains one thing within a word cap and stops. Over
  the cap, text is cut at a sentence boundary and flagged, so the failure shows
  up in metrics rather than only in a student's scroll bar.
- **Caveats stay outside the prose.** Source disagreement and unreliable
  extraction are carried in their own field. A warning buried in a paragraph is
  a warning nobody reads.
- **Completed steps are never regenerated.** A refresh, a resume or a provider
  change must not rewrite what a student was already shown.
"""

from __future__ import annotations

import re
import uuid as uuid_module
from dataclasses import asdict

import structlog

from app.providers.generation import (
    GenerationProvider,
    GenerationRequest,
    get_generation_provider,
)
from app.retrieval.answering import validate_citations
from app.tutor.concepts import ConceptPart, sentences, stems
from app.tutor.evidence import TopicEvidence
from app.tutor.interactions import build_interaction, topic_parts
from app.tutor.policy import PedagogyPolicy, get_policy
from app.tutor.prompts import (
    build_step_prompt,
    build_system_prompt,
    source_blocks,
)
from app.tutor.schemas import (
    ConfirmedTopicContext,
    ContentProvenance,
    Interaction,
    LearningSessionPlan,
    LessonCitation,
    LessonStep,
    LessonStepContent,
    MisconceptionObservation,
    StepStatus,
    StepType,
)
from app.tutor.visuals import build_visual

logger = structlog.get_logger(__name__)


class StepAlreadyCompleted(Exception):
    """Raised when a caller asks to regenerate a step the student finished.

    Completed learning history is stable. Regenerating a finished step would
    mean a student who refreshed the page saw a different lesson from the one
    they answered, and any evidence recorded against it would describe a
    question that no longer exists.
    """


class StepGenerationFailed(Exception):
    """A provider failure that left nothing usable.

    Carries `retryable` so the session layer can report a retryable error
    rather than losing the session. The session state itself is never touched
    by a failure here: it belongs to Laravel and was never in this service to
    lose.
    """

    def __init__(self, code: str, detail: str = "", retryable: bool = True) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail
        self.retryable = retryable


# Sentences introducing a worked example. A source's own example is always
# preferred over one this service constructs.
_EXAMPLE_MARKERS = re.compile(
    r"\b(for example|for instance|e\.?g\.?|consider|suppose|worked example|"
    r"example:)\b",
    re.IGNORECASE,
)

# A simple arithmetic statement, which is the one case where a new practice
# example can be derived from a supported rule without inventing a concept.
_ARITHMETIC = re.compile(r"\b(\d+)\s*([+\-*/x×])\s*(\d+)\s*=\s*(\d+)\b")


def cap_words(text: str, limit: int) -> tuple[str, bool]:
    """Trim to a word budget at a sentence boundary.

    Cutting mid-sentence would leave a fragment that reads as though the
    service broke. Cutting at the last complete sentence within budget reads as
    a short explanation, which is what it is.
    """
    words = text.split()
    if len(words) <= limit:
        return text.strip(), False

    kept: list[str] = []
    for sentence in sentences(text):
        candidate = kept + sentence.split()
        if kept and len(candidate) > limit:
            break
        kept = candidate
    if not kept:
        kept = words[:limit]
    return " ".join(kept).strip(), True


def _quote(sentence: str, citation: LessonCitation | None) -> str:
    """A source sentence with its locator, as the student will see it."""
    if citation is None:
        return sentence
    return f"{sentence} ({citation.locator})"


def _source_example(
    evidence: TopicEvidence, topic_title: str
) -> tuple[str, LessonCitation | None]:
    """An example the material itself gives, if there is one."""
    for result in evidence.supporting:
        for sentence in sentences(result.text):
            if _EXAMPLE_MARKERS.search(sentence) or _ARITHMETIC.search(sentence):
                if stems(topic_title) & stems(result.text):
                    return sentence, LessonCitation.from_search_result(result)
    return "", None


def derive_practice_example(evidence: TopicEvidence) -> str:
    """A new practice example that follows a rule the source states.

    Restricted to arithmetic, and deliberately so. Where a source teaches
    "2 + 2 = 4", another instance of the same operation introduces no concept
    the student has not been taught, and the arithmetic can be checked here
    rather than trusted. Anything broader - a new SQL table, a new scenario -
    smuggles in assumptions the material may not support, which is how an
    "example" ends up teaching something the course never covered.

    Whatever this returns is labelled as constructed, never cited to a page.
    """
    for result in evidence.supporting:
        match = _ARITHMETIC.search(result.text)
        if not match:
            continue
        left, operator, right, _ = match.groups()
        a, b = int(left) + 1, int(right)
        if operator in {"+"}:
            return f"{a} + {b} = {a + b}"
        if operator in {"*", "x", "×"}:
            return f"{a} {operator} {b} = {a * b}"
        if operator == "-" and a >= b:
            return f"{a} - {b} = {a - b}"
    return ""


def _explanation_body(
    evidence: TopicEvidence, topic_title: str, ordinal: int = 0
) -> tuple[str, list[LessonCitation]]:
    """The explanation for one concept, quoted from the material.

    `ordinal` lets a longer lesson explain a second idea in a second step
    rather than a longer first one, which is the difference between depth and
    volume.
    """
    collected: list[tuple[str, LessonCitation]] = []
    for result in evidence.supporting:
        citation = LessonCitation.from_search_result(result)
        for sentence in sentences(result.text):
            if len(sentence.split()) < 5:
                continue
            if stems(topic_title) & stems(sentence) or not collected:
                collected.append((sentence, citation))

    if not collected:
        return "", []

    index = min(ordinal, len(collected) - 1)
    sentence, citation = collected[index]
    return _quote(sentence, citation), [citation]


def _close_body(
    plan: LearningSessionPlan, evidence: TopicEvidence, topic_title: str
) -> str:
    covered = plan.learning_objective.rstrip(".")
    return (
        f"That covers {topic_title}. The aim was: {covered}. "
        f"Your materials are the source for everything above, and the "
        f"references are listed with each step."
    )


def _compose(
    step: LessonStep,
    plan: LearningSessionPlan,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    parts: list[ConceptPart],
    ordinal: int,
) -> tuple[str, list[LessonCitation], ContentProvenance]:
    """Build the body of a step from the sources, without a model."""
    step_type = step.step_type
    citations = evidence.citations()

    if step_type is StepType.GOAL:
        return (
            f"By the end of this step you should be able to: "
            f"{plan.learning_objective}",
            citations[:1],
            ContentProvenance.COURSE_SOURCE,
        )

    if step_type is StepType.ACTIVATE:
        prior = (
            topic.prerequisite_topic_titles[0]
            if topic.prerequisite_topic_titles
            else "this area"
        )
        return (
            f"Before we start on {topic.title}, a quick check on what it "
            f"builds on: {prior}.",
            [],
            ContentProvenance.COURSE_SOURCE,
        )

    if step_type in {StepType.EXPLAIN, StepType.MISCONCEPTION_REPAIR}:
        body, refs = _explanation_body(evidence, topic.title, ordinal)
        return body, refs or citations[:1], ContentProvenance.COURSE_SOURCE

    if step_type is StepType.EXAMPLE:
        sourced, citation = _source_example(evidence, topic.title)
        if sourced:
            return (
                f"An example from your materials: {_quote(sourced, citation)}",
                [citation] if citation else citations[:1],
                ContentProvenance.COURSE_SOURCE,
            )
        derived = derive_practice_example(evidence)
        if derived:
            return (
                f"Your materials give the rule but no second example, so here "
                f"is one built from that same rule to practise on: {derived}. "
                f"This one was constructed for practice and does not appear in "
                f"your materials.",
                citations[:1],
                ContentProvenance.AI_GENERATED_EXAMPLE,
            )
        body, refs = _explanation_body(evidence, topic.title, ordinal)
        return (
            f"Your materials state the rule but do not work through an "
            f"example of it. The rule itself: {body}",
            refs or citations[:1],
            ContentProvenance.COURSE_SOURCE,
        )

    if step_type is StepType.DIAGRAM:
        return (
            f"Here is {topic.title} laid out. The written version below says "
            f"the same thing.",
            citations[:1],
            ContentProvenance.COURSE_SOURCE,
        )

    if step_type is StepType.SUMMARY:
        named = ", ".join(part.label for part in parts[:3]) or topic.title
        return (
            f"So far on {topic.title}: {named}.",
            citations[:1],
            ContentProvenance.COURSE_SOURCE,
        )

    if step_type is StepType.CLOSE:
        return (
            _close_body(plan, evidence, topic.title),
            citations,
            ContentProvenance.COURSE_SOURCE,
        )

    # Every interactive step. The framing is one line; the question carries the
    # step, which is the whole point of the phase.
    return (
        "Now your turn.",
        citations[:1],
        ContentProvenance.COURSE_SOURCE,
    )


def _generated(
    step: LessonStep,
    plan: LearningSessionPlan,
    topic: ConfirmedTopicContext,
    course_title: str,
    evidence: TopicEvidence,
    provider: GenerationProvider,
    word_limit: int,
    recent_turns: list[str] | None,
    conversation_summary: str,
    integrity_context,
) -> tuple[str, list[LessonCitation], list[str]]:
    """Ask a model, then check its citations before trusting a word of it.

    Returns an empty body when validation fails, which the caller reads as
    "use the extractive composition". Returning the unvalidated text with a
    warning attached would put an unsupported claim in front of a student and
    rely on somebody reading the warning.
    """
    warnings: list[str] = []
    instructions = (
        build_system_prompt(plan.source_scope, integrity_context)
        + "\n\n"
        + build_step_prompt(
            step.step_type,
            plan.session_type,
            course_title,
            topic.title,
            plan.learning_objective,
            evidence.supporting,
            recent_turns=recent_turns,
            conversation_summary=conversation_summary,
            word_limit=word_limit,
            include_sources=False,
        )
    )

    try:
        result = provider.generate(
            GenerationRequest(
                instructions=instructions,
                sources=source_blocks(evidence.supporting),
                max_output_tokens=600,
            )
        )
    except Exception as exc:  # noqa: BLE001 - any provider fault is the same case
        logger.warning(
            "tutor.generation_failed",
            step_type=step.step_type.value,
            reason=type(exc).__name__,
        )
        raise StepGenerationFailed(
            code="generation_provider_failed",
            detail=type(exc).__name__,
            retryable=True,
        ) from exc

    if result.is_empty:
        return "", [], ["generation_empty"]

    citations, validation_warnings = validate_citations(
        result.text, evidence.supporting
    )
    warnings.extend(validation_warnings)

    if not citations:
        # The model wrote something plausible with nothing behind it. It does
        # not reach the student.
        warnings.append("citation_validation_failed")
        logger.warning(
            "tutor.citation_validation_failed",
            step_type=step.step_type.value,
            warnings=validation_warnings,
        )
        return "", [], warnings

    lesson_citations = [LessonCitation(**asdict(c)) for c in citations]
    return result.text, lesson_citations, warnings


def generate_step_content(
    step: LessonStep,
    plan: LearningSessionPlan,
    topic: ConfirmedTopicContext,
    evidence: TopicEvidence,
    course_title: str = "",
    provider: GenerationProvider | None = None,
    policy: PedagogyPolicy | None = None,
    misconception: MisconceptionObservation | None = None,
    recent_turns: list[str] | None = None,
    conversation_summary: str = "",
    integrity_context=None,
    trace_id: str = "",
) -> LessonStepContent:
    """The words for one step, grounded and within budget.

    Refuses to regenerate a completed step. Everything else is best effort,
    falling back to the extractive composition whenever a model cannot be
    trusted with the answer.
    """
    if step.status is StepStatus.COMPLETED:
        raise StepAlreadyCompleted(str(step.uuid))

    active = policy or get_policy()
    provider = provider or get_generation_provider()
    word_limit = active.concision.words_for(step.step_type)
    trace_id = trace_id or uuid_module.uuid4().hex

    parts, definition, _ = topic_parts(evidence, topic.title)
    ordinal = _ordinal_of(step, plan)

    warnings: list[str] = []
    body = ""
    citations: list[LessonCitation] = []
    provenance = ContentProvenance.COURSE_SOURCE

    if getattr(provider, "is_configured", False):
        body, citations, warnings = _generated(
            step,
            plan,
            topic,
            course_title,
            evidence,
            provider,
            word_limit,
            recent_turns,
            conversation_summary,
            integrity_context,
        )

    if not body:
        body, citations, provenance = _compose(
            step, plan, topic, evidence, parts, ordinal
        )

    # A repair step corrects one specific confusion, so its body is the
    # contrast rather than a general explanation.
    if step.step_type is StepType.MISCONCEPTION_REPAIR and misconception:
        body = f"{misconception.description} {misconception.contrast}".strip()
        citations = list(misconception.source_basis) or citations
        provenance = ContentProvenance.COURSE_SOURCE

    body, trimmed = cap_words(body, word_limit)
    if trimmed:
        warnings.append("step_truncated_to_word_limit")

    interaction: Interaction | None = None
    if step.interaction_required and step.interaction_type is not None:
        interaction = build_interaction(
            step.step_type, step.interaction_type, topic, evidence
        )
        if interaction is None:
            warnings.append("interaction_unavailable_for_sources")

    visual = None
    if step.step_type is StepType.DIAGRAM:
        visual = build_visual(
            topic.title,
            evidence,
            parts,
            sibling_names=list(topic.important_concepts),
        )
        if visual is None:
            warnings.append("visual_unavailable_for_sources")

    caveat = _caveat(evidence)

    content = LessonStepContent(
        step_uuid=step.uuid,
        step_type=step.step_type,
        sequence=step.sequence,
        title=_title(step.step_type, topic.title),
        body=body,
        objective=step.objective,
        interaction=interaction,
        visual=visual,
        citations=citations,
        provenance=provenance,
        confidence=evidence.confidence,
        estimated_minutes=step.estimated_minutes,
        caveat=caveat,
        conflict_citations=evidence.conflict_citations(),
        validation_warnings=warnings,
        is_supplementary=False,
        trace_id=trace_id,
    )

    logger.info(
        "tutor.step_generated",
        trace_id=trace_id,
        step_type=step.step_type.value,
        words=content.word_count,
        limit=word_limit,
        citations=len(citations),
        provenance=provenance.value,
        warnings=warnings,
    )
    return content


def _ordinal_of(step: LessonStep, plan: LearningSessionPlan) -> int:
    """Which occurrence of its own kind this step is.

    A second EXPLAIN step should explain the second idea, not repeat the first.
    """
    same = [s for s in plan.steps if s.step_type is step.step_type]
    same.sort(key=lambda s: s.sequence)
    for index, candidate in enumerate(same):
        if candidate.uuid == step.uuid:
            return index
    return 0


def _title(step_type: StepType, topic_title: str) -> str:
    return {
        StepType.ACTIVATE: "Before we start",
        StepType.GOAL: "What this step is for",
        StepType.EXPLAIN: topic_title,
        StepType.EXAMPLE: "An example",
        StepType.DIAGRAM: "Laid out",
        StepType.PREDICTION: "Predict the result",
        StepType.RECALL: "From memory",
        StepType.CLASSIFICATION: "Sort these",
        StepType.WORKED_PROBLEM: "Work it through",
        StepType.REFLECTION: "In your own words",
        StepType.KNOWLEDGE_CHECK: "Quick check",
        StepType.MISCONCEPTION_REPAIR: "One correction",
        StepType.SUMMARY: "So far",
        StepType.CLOSE: "Wrapping up",
    }.get(step_type, topic_title)


def _caveat(evidence: TopicEvidence) -> str:
    """The honest qualifier, kept out of the explanation itself.

    Disagreement first: a student reading two contradictory things needs to
    know before they try to reconcile them, not after.
    """
    if evidence.has_conflict:
        return (
            "Your uploaded sources disagree on this point. Both are shown "
            "rather than choosing between them."
        )
    if evidence.is_low_confidence:
        return (
            "Some of the material behind this was not extracted clearly, so "
            "treat it as less certain and check the original page."
        )
    if evidence.has_skipped_sources:
        pages = ", ".join(
            r.citation() for r in evidence.skipped_low_confidence[:2]
        )
        return (
            f"A page about this topic was not extracted clearly enough to "
            f"teach from and has been left out ({pages}), so this covers less "
            f"than your materials do."
        )
    return ""


def supplementary_step(
    step: LessonStep,
    topic_title: str,
    body: str,
    trace_id: str = "",
) -> LessonStepContent:
    """Content the student explicitly asked for from general knowledge.

    Carries no citations, because there are none to give, and is labelled at
    every level the contract has: the provenance value, the boolean, and a note
    in the student's own language. Supplementary explanation is useful and it
    is not the course; conflating the two would let general knowledge quietly
    become coverage, evidence and examinable scope.
    """
    return LessonStepContent(
        step_uuid=step.uuid,
        step_type=step.step_type,
        sequence=step.sequence,
        title=f"{topic_title} (supplementary)",
        body=body,
        objective=step.objective,
        citations=[],
        provenance=ContentProvenance.SUPPLEMENTARY,
        confidence=0.0,
        estimated_minutes=step.estimated_minutes,
        supplementary_note=(
            "This explanation does not come from your course materials. It is "
            "general background, and it is not evidence about what your course "
            "covers or what is examinable."
        ),
        is_supplementary=True,
        trace_id=trace_id or uuid_module.uuid4().hex,
    )
