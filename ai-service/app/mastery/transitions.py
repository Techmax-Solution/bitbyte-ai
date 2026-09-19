"""What changed, and whether it was worth saying.

Two jobs, and the second is the harder one.

**Detecting a change.** Comparing two snapshots is easy. Deciding which
differences matter is not, and getting it wrong is expensive in both directions:
announce every movement and the mastery display flickers daily for reasons no
student caused, until everyone learns to ignore it; announce too few and a
student is never told their understanding shifted.

So a change is reported when something a person would notice moved - the state,
the confidence, a misconception's status, or the score by a material amount.
A score drifting from 0.6701 to 0.6703 is not news.

**Describing it neutrally.** Mastery can go down. When it does, the explanation
describes the evidence, never the person. "Recent evidence on LEFT JOIN was
weaker, and your last successful review was 18 days ago" is a fact about
answers. "You are getting worse" is a judgement about a student, and it is both
unkind and not something this model is entitled to conclude.
"""

from __future__ import annotations

from datetime import datetime

from app.mastery.policy import MasteryPolicy, get_policy
from app.mastery.schemas import (
    Confidence,
    MasteryChangeEvent,
    MasteryExplanation,
    MasteryState,
    ReasonCode,
    TopicMasterySnapshot,
)

# Reason codes that describe the evidence improving, for phrasing an
# explanation the right way round.
_UPWARD = frozenset(
    {
        ReasonCode.RECENT_INDEPENDENT_SUCCESS,
        ReasonCode.APPLICATION_SUCCESS,
        ReasonCode.DELAYED_RETRIEVAL_SUCCESS,
        ReasonCode.REPEATED_SUCCESS_OVER_TIME,
        ReasonCode.VARIED_EVIDENCE,
        ReasonCode.MISCONCEPTION_RESOLVED,
        ReasonCode.HARDER_QUESTIONS_ANSWERED,
    }
)

# Plain phrasing for each code. Written once here so that every surface says the
# same thing, and so that nothing has to be generated to produce a sentence.
_PHRASES: dict[ReasonCode, str] = {
    ReasonCode.RECENT_INDEPENDENT_SUCCESS: "recent answers were correct without hints",
    ReasonCode.APPLICATION_SUCCESS: "an application question was answered correctly",
    ReasonCode.DELAYED_RETRIEVAL_SUCCESS: "material was recalled after a gap of days",
    ReasonCode.REPEATED_SUCCESS_OVER_TIME: "success repeated across several days",
    ReasonCode.VARIED_EVIDENCE: "evidence came from several kinds of activity",
    ReasonCode.MISCONCEPTION_RESOLVED: "an earlier misunderstanding was cleared up",
    ReasonCode.HARDER_QUESTIONS_ANSWERED: "harder questions were answered correctly",
    ReasonCode.RECENT_WEAK_EVIDENCE: "a recent answer was incorrect",
    ReasonCode.REPEATED_RECENT_FAILURE: "several recent answers were incorrect",
    ReasonCode.UNRESOLVED_MISCONCEPTION: "a specific misunderstanding keeps recurring",
    ReasonCode.EVIDENCE_AGED: "the most recent evidence is some time old",
    ReasonCode.EVIDENCE_INVALIDATED: "a question was withdrawn, so its answer no "
    "longer counts",
    ReasonCode.NOT_ENOUGH_EVIDENCE: "there is not yet enough evidence to say",
    ReasonCode.LOW_EVIDENCE_VARIETY: "the evidence is all of one kind",
    ReasonCode.NO_APPLICATION_EVIDENCE: "the topic has not yet been applied to "
    "anything new",
    ReasonCode.NO_DELAYED_RETRIEVAL: "nothing has been recalled after a gap yet",
    ReasonCode.HINT_DEPENDENT_SUCCESS: "most correct answers came after hints",
    ReasonCode.SUBSKILL_COVERAGE_INCOMPLETE: "parts of this topic have not been "
    "assessed",
    ReasonCode.SCOPE_EXPANDED: "new material widened what this topic covers",
    ReasonCode.LOW_SOURCE_QUALITY: "the source material was read poorly",
    ReasonCode.LOW_QUESTION_QUALITY: "some questions were low confidence",
    ReasonCode.SAME_SESSION_ONLY: "the evidence all comes from one sitting",
}


def is_material(
    previous: TopicMasterySnapshot | None,
    current: TopicMasterySnapshot,
    policy: MasteryPolicy | None = None,
) -> tuple[bool, list[str]]:
    """Whether a change is worth reporting, and what kind it was.

    The first estimate for a topic counts as material only once it says
    something: arriving at "not enough evidence" is the starting position, not
    news.
    """
    active = policy or get_policy()
    rules = active.change
    kinds: list[str] = []

    if previous is None:
        if current.state is MasteryState.NOT_ENOUGH_EVIDENCE:
            return False, []
        return True, ["first_estimate"]

    if rules.emit_on_state_change and previous.state is not current.state:
        kinds.append("state_changed")

    if rules.emit_on_confidence_change and previous.confidence is not (
        current.confidence
    ):
        kinds.append("confidence_changed")

    before = previous.internal_score
    after = current.internal_score
    if before is not None and after is not None:
        delta = abs(after - before)
        if delta >= rules.material_score_delta:
            kinds.append("score_moved")
    elif before is None and after is not None:
        kinds.append("score_established")

    if rules.emit_on_misconception_change:
        was = {m.code: m.status for m in previous.misconceptions}
        now = {m.code: m.status for m in current.misconceptions}
        if was != now:
            kinds.append("misconception_changed")

    if previous.evidence_summary.invalid_events != (
        current.evidence_summary.invalid_events
    ):
        kinds.append("evidence_invalidated")

    return bool(kinds), kinds


def change_event(
    previous: TopicMasterySnapshot | None,
    current: TopicMasterySnapshot,
    now: datetime | None = None,
    policy: MasteryPolicy | None = None,
) -> MasteryChangeEvent | None:
    """A structured record of a material change, or nothing.

    Returning `None` is the common case and is the point: most recomputations
    move nothing a student would notice, and staying quiet is what keeps the
    ones that do mean something.
    """
    material, kinds = is_material(previous, current, policy)
    if not material:
        return None

    return MasteryChangeEvent(
        student_uuid=current.student_uuid,
        course_uuid=current.course_uuid,
        topic_uuid=current.topic_uuid,
        previous_state=(
            previous.state if previous else MasteryState.NOT_ENOUGH_EVIDENCE
        ),
        new_state=current.state,
        previous_confidence=previous.confidence if previous else Confidence.LOW,
        new_confidence=current.confidence,
        previous_score=previous.internal_score if previous else None,
        new_score=current.internal_score,
        reason_codes=list(current.reason_codes),
        change_kinds=kinds,
        occurred_at=now or current.computed_at,
    )


def explain(
    current: TopicMasterySnapshot,
    previous: TopicMasterySnapshot | None = None,
) -> MasteryExplanation:
    """Why the estimate is what it is, in words a student can read.

    Assembled from the reason codes rather than written alongside them. That
    ordering is the safeguard: a sentence composed independently could describe
    something the model did not do, and the student would have no way to tell.

    A language model could later rephrase this more warmly. It must not be what
    decides the content, and it is given the codes rather than the evidence so
    that it cannot reach a different conclusion from the arithmetic.
    """
    contributing = [
        _PHRASES[code]
        for code in current.reason_codes
        if code in _UPWARD and code in _PHRASES
    ]
    limiting = [
        _PHRASES[code]
        for code in current.reason_codes
        if code not in _UPWARD and code in _PHRASES
    ]

    return MasteryExplanation(
        topic_uuid=current.topic_uuid,
        topic_title=current.topic_title,
        previous_state=previous.state if previous else None,
        new_state=current.state,
        confidence=current.confidence,
        reason_codes=list(current.reason_codes),
        contributing_factors=contributing,
        limiting_factors=limiting,
        summary=_summarise(current, previous, contributing, limiting),
    )


def _readable(state: MasteryState) -> str:
    return {
        MasteryState.NOT_ENOUGH_EVIDENCE: "Not enough evidence",
        MasteryState.EMERGING: "Emerging",
        MasteryState.DEVELOPING: "Developing",
        MasteryState.SECURE: "Secure",
        MasteryState.STRONG: "Strong",
    }[state]


def _summarise(
    current: TopicMasterySnapshot,
    previous: TopicMasterySnapshot | None,
    contributing: list[str],
    limiting: list[str],
) -> str:
    """One or two sentences, built from the codes.

    Deliberately flat in tone. This text appears next to a number describing
    somebody's understanding of their own course, and the failure mode is not
    dullness - it is a system that sounds like it is grading a person.
    """
    topic = current.topic_title or "This topic"

    if current.state is MasteryState.NOT_ENOUGH_EVIDENCE:
        return (
            f"{topic} has not been assessed enough to say anything yet. "
            "A few questions will establish a starting point."
        )

    state_text = _readable(current.state)
    confidence_text = f"{current.confidence.value} confidence"

    if previous is None or previous.state is current.state:
        opening = f"{topic} is {state_text}, with {confidence_text}."
    else:
        opening = (
            f"{topic} moved from {_readable(previous.state)} to {state_text}, "
            f"with {confidence_text}."
        )

    parts = [opening]
    if contributing:
        parts.append("That reflects " + _join(contributing[:3]) + ".")
    if limiting:
        # Phrased as what the evidence has not covered, not as a shortcoming.
        parts.append("Still to come: " + _join(limiting[:2]) + ".")
    return " ".join(parts)


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]
