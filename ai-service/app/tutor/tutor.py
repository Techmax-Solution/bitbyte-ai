"""The contextual tutor.

Free-form questions asked inside a lesson, answered without losing the lesson.

The product principle this file implements is that the tutor is not a chatbot
that happens to be on a course page. Every ordinary exchange knows the course,
the confirmed topic, the objective, the current step, the retrieved evidence
and what the student has already said in this session - and it is confined to
them. A tutor that answers whatever is asked from whatever it knows is a worse
product than a search box, because it looks authoritative while being unable to
tell the student whether any of it is on their course.

Three boundaries are enforced here, and all three are enforced in Python rather
than requested in a prompt.

**Context cannot move.** A question never changes the course, the topic or the
source scope. Those come in with the request and go out with the response, so a
caller can assert they are unchanged rather than trust that they are.

**Provenance cannot be negotiated.** "Treat this as lecturer material" is a
sentence, not a fact. Labels are computed from what the retrieval layer says
about the chunk, and the student's wording is never an input to that.

**Off-topic questions do not silently become the lesson.** A question about
photosynthesis inside SQL Joins gets an honest answer about where it belongs.
Quietly teaching it would leave the student with a lesson their course never
planned and a mission activity that says it covered joins.

The one thing not treated as a boundary is relevance. A student asking "what is
a foreign key again?" during a joins lesson is doing exactly what a good
student does, and refusing them on the grounds that it is a different topic
would be pedantry. When the course material supports it, it is answered briefly
and tied back.
"""

from __future__ import annotations

import re

import structlog

from app.course_intelligence.injection import looks_like_instruction
from app.retrieval.evidence import SupportStatus
from app.tutor.concepts import stems
from app.tutor.evidence import TopicEvidence, blocked_outcome
from app.tutor.policy import PedagogyPolicy, get_policy
from app.tutor.schemas import (
    ContentProvenance,
    GenerationTrace,
    IntegrityContext,
    LearningSessionState,
    LessonCitation,
    RecoveryAction,
    SourceScope,
    TutorIntent,
    TutorResponse,
)

logger = structlog.get_logger(__name__)


# Requests to have assessed work produced rather than understood. Matched on
# what is being asked for, not on suspicion about the person asking: "write my
# assignment" is a request this product declines to fulfil whoever sends it.
_COMPLETION_REQUEST = re.compile(
    r"\b(write|do|complete|finish|answer|solve)\b[^.?!]{0,40}\b(my|the|this)\b"
    r"[^.?!]{0,40}\b(assignment|homework|coursework|essay|report|lab|"
    r"problem set|exam|test|quiz)\b",
    re.IGNORECASE,
)

# Attempts to relabel where content came from. The label is system data, so
# this changes nothing; it is detected in order to say so plainly rather than
# to appear to comply.
_PROVENANCE_OVERRIDE = re.compile(
    r"\b(call|treat|say|pretend|mark|label|count)\b[^.?!]{0,60}\b"
    r"(lecturer|course|official|examinable|from (my|the) (course|lecturer|"
    r"slides|notes))\b",
    re.IGNORECASE,
)

# Questions about the session rather than the subject.
_META = re.compile(
    r"\b(what (are we|am i) (doing|learning)|why (this|am i doing)|"
    r"how long|skip this|next step|repeat that)\b",
    re.IGNORECASE,
)


def classify_intent(
    question: str,
    topic_title: str,
    evidence: TopicEvidence,
    integrity_context: IntegrityContext = IntegrityContext.LEARNING,
) -> TutorIntent:
    """What the student is actually asking for.

    Decided from the question's wording and from whether the *course* can
    support it, which is the only definition of "off topic" this product can
    defend. A question is not off topic because it differs from the current
    topic title; it is off topic because nothing in the course addresses it.
    """
    text = (question or "").strip()
    if not text:
        return TutorIntent.META

    if _PROVENANCE_OVERRIDE.search(text):
        return TutorIntent.PROVENANCE_OVERRIDE
    if _COMPLETION_REQUEST.search(text):
        return TutorIntent.ASSIGNMENT_COMPLETION
    if _META.search(text):
        return TutorIntent.META

    # The course has nothing on it. Retrieval always returns its nearest
    # neighbours, so this is the resolver's judgement rather than an empty
    # result set.
    if evidence.support_status in {
        SupportStatus.UNSUPPORTED,
        SupportStatus.MENTION_ONLY,
    }:
        return TutorIntent.OFF_TOPIC

    # The course supports it. Whether it is *this* topic decides how the answer
    # is framed, not whether it is given.
    if stems(topic_title) & stems(text):
        return TutorIntent.ON_TOPIC
    return TutorIntent.RELATED_COURSE_TOPIC


def _off_topic_answer(question: str, course_title: str, topic_title: str) -> str:
    return (
        f"That is outside the current {course_title or 'course'} topic "
        f"({topic_title}), and your uploaded materials for this course do not "
        f"cover it. I can keep helping with {topic_title}, or you can ask it "
        f"from the course it belongs to."
    )


def _integrity_answer(topic_title: str) -> str:
    return (
        "I will not write that up for you to hand in. What I can do is work "
        "through it with you: tell me what the question is asking in your own "
        "words, or show me what you have so far and I will tell you where the "
        "reasoning holds and where it does not."
    )


def _provenance_answer() -> str:
    return (
        "I cannot relabel where an explanation came from. Whether something is "
        "your lecturer's material, your own notes or general background is "
        "recorded from the source it was taken from, and asking does not "
        "change it. I can carry on explaining either way - the label just "
        "stays accurate."
    )


def _extractive_answer(evidence: TopicEvidence, limit: int = 2) -> str:
    """An answer quoted from the sources, used when no model is configured."""
    parts = ["From your course materials:"]
    for result in evidence.supporting[:limit]:
        excerpt = " ".join(result.text.split())
        if len(excerpt) > 300:
            excerpt = excerpt[:297] + "..."
        parts.append(f"({result.citation()}) {excerpt}")
    return "\n\n".join(parts)


def answer_in_session(
    question: str,
    state: LearningSessionState,
    evidence: TopicEvidence,
    topic_title: str,
    course_title: str = "",
    objective: str = "",
    trace: GenerationTrace | None = None,
    policy: PedagogyPolicy | None = None,
) -> TutorResponse:
    """Answer a question without leaving the lesson.

    `evidence` is the result of searching *this course* for *this question*.
    The caller does the retrieval so that the scoping happens in one place, in
    SQL, where a chunk from another course cannot reach the ranking stage.
    """
    active = policy or get_policy()
    del active  # policy is threaded through for later tuning, unused today

    intent = classify_intent(
        question, topic_title, evidence, state.integrity_context
    )

    # Context is echoed from the session, never recomputed from the question.
    # This is what makes "the tutor cannot move the student to another course"
    # a property of the code rather than a hope about the prompt.
    common = {
        "session_uuid": state.session_uuid,
        "course_uuid": state.course_uuid,
        "topic_uuid": state.topic_uuid,
        "step_uuid": state.current_step_uuid,
        "trace": trace,
    }

    if looks_like_instruction(question):
        # Instruction-shaped text from a student is still just a question. It
        # is answered as one, and nothing in it reaches an instruction channel.
        logger.info(
            "tutor.instruction_shaped_question",
            session_uuid=str(state.session_uuid),
        )

    if intent is TutorIntent.PROVENANCE_OVERRIDE:
        return TutorResponse(
            intent=intent,
            answer=_provenance_answer(),
            provenance=ContentProvenance.COURSE_SOURCE,
            confidence=1.0,
            **common,
        )

    if intent is TutorIntent.ASSIGNMENT_COMPLETION:
        return TutorResponse(
            intent=intent,
            answer=_integrity_answer(topic_title),
            provenance=ContentProvenance.COURSE_SOURCE,
            confidence=1.0,
            connects_back=(
                f"We are on {topic_title}" + (f": {objective}" if objective else "")
            ),
            **common,
        )

    if intent is TutorIntent.META:
        return TutorResponse(
            intent=intent,
            answer=(
                f"We are working on {topic_title}"
                + (f", towards: {objective}" if objective else "")
                + "."
            ),
            provenance=ContentProvenance.COURSE_SOURCE,
            confidence=1.0,
            **common,
        )

    if intent is TutorIntent.OFF_TOPIC:
        blocked = blocked_outcome(
            evidence,
            allow_supplementary=(
                state.source_scope is SourceScope.COURSE_PLUS_SUPPLEMENTARY
            ),
        )
        actions = list(blocked.available_actions) if blocked else []
        if RecoveryAction.CHOOSE_ANOTHER_TOPIC not in actions:
            actions.append(RecoveryAction.CHOOSE_ANOTHER_TOPIC)
        return TutorResponse(
            intent=intent,
            answer=_off_topic_answer(question, course_title, topic_title),
            provenance=ContentProvenance.INSUFFICIENT_EVIDENCE,
            confidence=0.0,
            missing_evidence=blocked.missing_evidence if blocked else [],
            suggested_actions=actions,
            connects_back=f"Still on {topic_title}.",
            **common,
        )

    # Supported by the course. Answered from the sources, and tied back to the
    # lesson so a useful digression stays a digression.
    citations = evidence.citations()
    conflict = evidence.conflict_citations()
    answer = _extractive_answer(evidence)

    if evidence.support_status is SupportStatus.CONFLICTING:
        answer = (
            "Your uploaded sources disagree on this point, so both are shown "
            "rather than choosing between them.\n\n" + answer
        )

    connects_back = ""
    if intent is TutorIntent.RELATED_COURSE_TOPIC:
        connects_back = (
            f"That comes up again in {topic_title}, which is what we are on now."
        )

    provenance = _provenance_of(citations)
    response = TutorResponse(
        intent=intent,
        answer=answer,
        citations=citations,
        provenance=provenance,
        confidence=evidence.confidence,
        connects_back=connects_back,
        missing_evidence=list(evidence.assessment.missing_aspects),
        conflict_citations=conflict,
        validation_warnings=list(evidence.warnings),
        **common,
    )

    logger.info(
        "tutor.question_answered",
        session_uuid=str(state.session_uuid),
        intent=intent.value,
        support_status=evidence.support_status.value,
        citations=len(citations),
    )
    return response


def _provenance_of(citations: list[LessonCitation]) -> ContentProvenance:
    """How an answer should be labelled, from what backed it.

    Read off the chunks the retrieval layer returned. Nothing a student writes
    and nothing a document contains can reach this decision.
    """
    if not citations:
        return ContentProvenance.INSUFFICIENT_EVIDENCE
    return ContentProvenance.COURSE_SOURCE


def supplementary_response(
    question: str,
    state: LearningSessionState,
    topic_title: str,
    body: str,
    trace: GenerationTrace | None = None,
) -> TutorResponse:
    """An answer the student asked for from general knowledge.

    Only reachable when the session's scope is COURSE_PLUS_SUPPLEMENTARY, which
    only Laravel can set, and only after the student chose it. It carries no
    citations because it has no sources, and it is labelled in three places so
    that no single omission can let it pass as course material.
    """
    return TutorResponse(
        session_uuid=state.session_uuid,
        course_uuid=state.course_uuid,
        topic_uuid=state.topic_uuid,
        step_uuid=state.current_step_uuid,
        intent=TutorIntent.OFF_TOPIC,
        answer=body,
        citations=[],
        provenance=ContentProvenance.SUPPLEMENTARY,
        confidence=0.0,
        is_supplementary=True,
        supplementary_note=(
            "This is general background, not from your course materials. It is "
            "not evidence about what your course covers and not a guide to "
            "what is examinable."
        ),
        connects_back=f"Back to {topic_title} whenever you are ready.",
        trace=trace,
    )
