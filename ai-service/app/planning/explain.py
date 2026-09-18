"""Turning reason codes into sentences.

Explanations are generated **from** the structured reasons, never alongside
them. That direction matters: a model asked to justify a plan it did not make
will produce something fluent and unfalsifiable, and the one thing it must
never say is the thing students most want to hear — that a topic will be on the
exam. Nothing in the system knows that.

So the deterministic path is the real one. Every reason code has a sentence,
the sentences compose, and the result is always available with no provider
configured. A language model may later smooth the phrasing, and it is given the
codes and nothing else, so the worst it can do is word the same facts
differently.

The register is deliberately flat. This text appears to someone deciding
whether to trust a plan, and confident language about uncertain things is how
that trust is spent.
"""

from __future__ import annotations

from app.planning.schemas import (
    AssessmentContext,
    PlannedActivity,
    ReasonCode,
)

# One clause per reason, written to join with "and".
_CLAUSES = {
    ReasonCode.EXAM_APPROACHING: "your assessment is coming up",
    ReasonCode.PREREQUISITE_BLOCKER: "several later topics build on it",
    ReasonCode.LOW_COVERAGE: "your materials cover it only lightly",
    ReasonCode.NO_COVERAGE: "no material in your course covers it yet",
    ReasonCode.RETRIEVAL_DUE: "it is due for review",
    ReasonCode.PLANNED_NEW_TOPIC: "it is the next topic in your course",
    ReasonCode.MISSED_RECOVERY: "it was planned for a session you missed",
    ReasonCode.RECENT_WEAK_EVIDENCE: "recent work suggested it needs another look",
    ReasonCode.HIGH_PRIORITY_SCOPE: "it is central to this course",
    ReasonCode.STUDENT_SELECTED: "you asked for it",
    ReasonCode.COURSE_STARVATION_PROTECTION: "this course has not come up in a while",
    ReasonCode.DEPENDENCY_SEQUENCE: "it comes before the topics that follow",
    ReasonCode.ASSESSMENT_IMPORTANT: "it carries significant assessment weight",
    ReasonCode.FITS_AVAILABLE_TIME: "it fits the time you have today",
}

# The order reasons are worth hearing in. A student scanning one line wants the
# deadline and the blocker first; that a topic happens to be next in sequence is
# true of most topics and explains least.
_PRIORITY = [
    ReasonCode.STUDENT_SELECTED,
    ReasonCode.NO_COVERAGE,
    ReasonCode.EXAM_APPROACHING,
    ReasonCode.PREREQUISITE_BLOCKER,
    ReasonCode.RETRIEVAL_DUE,
    ReasonCode.MISSED_RECOVERY,
    ReasonCode.LOW_COVERAGE,
    ReasonCode.RECENT_WEAK_EVIDENCE,
    ReasonCode.DEPENDENCY_SEQUENCE,
    ReasonCode.ASSESSMENT_IMPORTANT,
    ReasonCode.HIGH_PRIORITY_SCOPE,
    ReasonCode.COURSE_STARVATION_PROTECTION,
    ReasonCode.PLANNED_NEW_TOPIC,
    ReasonCode.FITS_AVAILABLE_TIME,
]

MAX_CLAUSES = 2


def _deadline_clause(assessment: AssessmentContext | None) -> str | None:
    """A deadline stated as a count, because the count is known exactly.

    Phrased as elapsed days rather than as a prediction. "Your exam is in 12
    days" is arithmetic; "this will come up in your exam" is a claim nothing in
    the system can support.
    """
    if assessment is None or assessment.days_until is None:
        return None
    if assessment.days_until == 0:
        return f"{assessment.title or 'your assessment'} is today"
    if assessment.days_until == 1:
        return f"{assessment.title or 'your assessment'} is tomorrow"
    return f"{assessment.title or 'your assessment'} is in {assessment.days_until} days"


def explain_activity(activity: PlannedActivity) -> str:
    """Why this activity, in one sentence.

    Never mentions internal scores or weights. Those are how the decision was
    reached; the reasons are what it was reached from, and only the second is
    the student's business.
    """
    ordered = [code for code in _PRIORITY if code in activity.reason_codes]
    if not ordered:
        return ""

    clauses: list[str] = []
    for code in ordered[:MAX_CLAUSES]:
        if code is ReasonCode.EXAM_APPROACHING:
            deadline = _deadline_clause(activity.assessment_context)
            clauses.append(deadline or _CLAUSES[code])
        else:
            clauses.append(_CLAUSES[code])

    topic = activity.topic_title or "This"
    if activity.is_coverage_recovery:
        return (
            f"{topic} is on your course, but {clauses[0]}. "
            "Adding material would let it be taught."
        )

    joined = clauses[0] if len(clauses) == 1 else f"{clauses[0]} and {clauses[1]}"
    return f"{topic}: {joined}."


def explain_mission(activities: list[PlannedActivity], total_minutes: int) -> str:
    """One line describing the session as a whole."""
    if not activities:
        return "Nothing is due today."

    courses = len({a.course_uuid for a in activities})
    lead = [code for code in _PRIORITY if code in activities[0].reason_codes]

    opening = f"{total_minutes} minutes across {courses} course"
    if courses != 1:
        opening += "s"

    if lead and lead[0] in {
        ReasonCode.EXAM_APPROACHING,
        ReasonCode.PREREQUISITE_BLOCKER,
        ReasonCode.RETRIEVAL_DUE,
    }:
        return f"{opening}, starting with what is most time-sensitive."
    return f"{opening}."


def describe_activities(activities: list[PlannedActivity]) -> None:
    """Fill in each activity's summary, in place."""
    for activity in activities:
        if not activity.reason_summary:
            activity.reason_summary = explain_activity(activity)
