"""Reading a finished mock.

Two jobs: turn marked answers into a result, and say what the pattern of those
answers shows.

The second one is where this could go badly wrong, so the rule is narrow.
**Every finding is a statement about the answers, never about the person.**
"Application questions were missed while recall questions were correct" is a
property of a paper. "Careless", "unmotivated", "anxious" and "not trying" are
guesses about somebody's mind that this product has no standing to make, no
evidence for, and no way to be held to account for.

Even the genuine case - an answer that contradicts something the student got
right ten minutes earlier - is reported as **inconsistent**, which is what the
data shows, rather than as carelessness, which is an explanation nobody checked.

A mock is one observation. Nothing here may present it as a prediction of a real
result.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID

import structlog

from app.assessments.schemas import (
    Question,
    QuestionEvaluation,
    SkillType,
)
from app.mastery.schemas import AdaptationSignal, Confidence, SignalType
from app.revision.policy import RevisionPolicyConfig, get_policy
from app.revision.schemas import (
    ErrorPattern,
    MockAttemptSnapshot,
    MockResult,
    TopicMockPerformance,
)
from app.tutor.schemas import CorrectnessState

logger = structlog.get_logger(__name__)

# Skills that ask for more than recognition, used to tell a recall gap from an
# application gap - which want different work.
APPLICATION_SKILLS = frozenset(
    {SkillType.APPLICATION, SkillType.ANALYSIS, SkillType.TRANSFER}
)


def analyse(
    mock: MockAttemptSnapshot,
    questions: Sequence[Question],
    evaluations: Sequence[QuestionEvaluation],
    invalidated_question_uuids: Sequence[UUID] = (),
    now: datetime | None = None,
    policy: RevisionPolicyConfig | None = None,
) -> MockResult:
    """What a finished mock showed.

    Invalidated questions are excluded from the score rather than marked wrong.
    A student who answered a broken question should be neither penalised nor
    credited for it: it simply is not part of what the paper measured, and the
    denominator changes to match.
    """
    active = policy or get_policy()
    moment = now or datetime.now(UTC)
    excluded = set(invalidated_question_uuids)
    by_uuid = {q.uuid: q for q in questions}

    raw = maximum = 0.0
    valid = ungraded = hints = 0
    topics: dict[UUID | None, dict] = {}
    by_difficulty: dict[str, list[float]] = {}
    by_skill: dict[str, list[float]] = {}
    misconceptions: list[str] = []

    for evaluation in evaluations:
        question = by_uuid.get(evaluation.question_uuid)
        if question is None or evaluation.question_uuid in excluded:
            continue
        if not evaluation.is_gradable:
            ungraded += 1
            continue

        valid += 1
        raw += evaluation.raw_score
        maximum += evaluation.max_score
        if evaluation.hint_used:
            hints += 1
        misconceptions.extend(m.misconception_code for m in evaluation.misconceptions)

        entry = topics.setdefault(
            question.topic_uuid,
            {
                "title": question.topic_title, "n": 0,
                "correct": 0, "raw": 0.0, "max": 0.0,
            },
        )
        entry["n"] += 1
        entry["raw"] += evaluation.raw_score
        entry["max"] += evaluation.max_score
        if evaluation.correctness is CorrectnessState.CORRECT:
            entry["correct"] += 1

        share = (
            evaluation.raw_score / evaluation.max_score if evaluation.max_score else 0.0
        )
        by_difficulty.setdefault(question.difficulty.value, []).append(share)
        by_skill.setdefault(question.skill_type.value, []).append(share)

    performance = [
        TopicMockPerformance(
            topic_uuid=uuid,
            title=data["title"],
            questions=data["n"],
            correct=data["correct"],
            raw_score=round(data["raw"], 4),
            max_score=round(data["max"], 4),
        )
        for uuid, data in topics.items()
    ]

    result = MockResult(
        mock_uuid=mock.mock_uuid,
        attempt_uuid=mock.attempt_uuid,
        student_uuid=mock.student_uuid,
        course_uuid=mock.course_uuid,
        mode=mock.mode,
        raw_score=round(raw, 4),
        max_score=round(maximum, 4),
        question_count=mock.question_count,
        valid_question_count=valid,
        invalidated_question_count=len(excluded),
        ungraded_question_count=ungraded,
        topic_performance=performance,
        difficulty_performance={
            name: round(sum(v) / len(v), 4) for name, v in by_difficulty.items()
        },
        skill_performance={
            name: round(sum(v) / len(v), 4) for name, v in by_skill.items()
        },
        misconception_codes=sorted(set(misconceptions)),
        scope_coverage=mock.scope_coverage,
        hint_count=hints,
        # No help was taken. Whether help was available is the mode's job to
        # say, and it travels separately so Phase 8 can weigh both.
        independent=hints == 0,
        duration_seconds=(
            int((mock.submitted_at - mock.started_at).total_seconds())
            if mock.submitted_at and mock.started_at
            else None
        ),
        completed_at=mock.submitted_at or moment,
    )

    patterns = detect_patterns(result, questions, evaluations, active)
    signals = post_mock_signals(result, patterns, active)
    result = result.model_copy(update={"error_patterns": patterns, "signals": signals})

    logger.info(
        "revision.mock_analysed",
        mock_uuid=str(mock.mock_uuid),
        mode=mock.mode.value,
        valid_questions=valid,
        invalidated=len(excluded),
        scope_coverage=mock.scope_coverage,
        patterns=[p.code for p in patterns],
    )
    return result


def detect_patterns(
    result: MockResult,
    questions: Sequence[Question],
    evaluations: Sequence[QuestionEvaluation],
    policy: RevisionPolicyConfig | None = None,
) -> list[ErrorPattern]:
    """What the shape of the answers shows.

    Only patterns the data supports, and only ones that suggest different work.
    A recall gap and an application gap look identical in a total and want
    opposite responses, which is the whole reason for looking.
    """
    del policy
    patterns: list[ErrorPattern] = []
    by_uuid = {q.uuid: q for q in questions}

    recall = [
        e for e in evaluations
        if (q := by_uuid.get(e.question_uuid)) is not None
        and q.skill_type not in APPLICATION_SKILLS
        and e.is_gradable
    ]
    applied = [
        e for e in evaluations
        if (q := by_uuid.get(e.question_uuid)) is not None
        and q.skill_type in APPLICATION_SKILLS
        and e.is_gradable
    ]

    def correct_share(items: Sequence[QuestionEvaluation]) -> float:
        if not items:
            return 0.0
        return sum(
            1 for e in items if e.correctness is CorrectnessState.CORRECT
        ) / len(items)

    if len(applied) >= 2 and len(recall) >= 2:
        recall_share = correct_share(recall)
        applied_share = correct_share(applied)
        if recall_share - applied_share >= 0.3:
            patterns.append(ErrorPattern(
                code="application_gap",
                description=(
                    "Questions asking the material to be applied were answered "
                    "less often than questions asking it to be recalled."
                ),
                occurrences=sum(
                    1 for e in applied if e.correctness is not CorrectnessState.CORRECT
                ),
                confidence=Confidence.MEDIUM,
            ))
        elif applied_share - recall_share >= 0.3:
            patterns.append(ErrorPattern(
                code="recall_gap",
                description=(
                    "Questions asking for recall were answered less often than "
                    "questions asking the material to be applied."
                ),
                occurrences=sum(
                    1 for e in recall if e.correctness is not CorrectnessState.CORRECT
                ),
                confidence=Confidence.MEDIUM,
            ))

    if result.misconception_codes:
        patterns.append(ErrorPattern(
            code="repeated_misconception",
            description=(
                "The same specific misunderstanding appeared in more than one "
                "answer."
            ),
            occurrences=len(result.misconception_codes),
            confidence=Confidence.MEDIUM,
        ))

    weak_topics = [
        t for t in result.topic_performance
        if t.questions >= 2 and t.max_score and t.raw_score / t.max_score < 0.4
    ]
    if weak_topics:
        patterns.append(ErrorPattern(
            code="topic_gap",
            description="Some topics were answered much less well than others.",
            topic_uuids=[t.topic_uuid for t in weak_topics if t.topic_uuid],
            occurrences=len(weak_topics),
            confidence=Confidence.MEDIUM,
        ))

    # An answer contradicting an earlier correct one on the same topic. Reported
    # as inconsistency, which is what the data shows - not as carelessness,
    # which is an explanation nobody checked and nobody could check.
    for topic in result.topic_performance:
        if topic.questions >= 3 and topic.max_score:
            share = topic.raw_score / topic.max_score
            if 0.4 <= share <= 0.7:
                patterns.append(ErrorPattern(
                    code="inconsistent_within_topic",
                    description=(
                        f"Answers on {topic.title or 'this topic'} were correct "
                        "in some cases and not in others."
                    ),
                    topic_uuids=[topic.topic_uuid] if topic.topic_uuid else [],
                    occurrences=topic.questions - topic.correct,
                    confidence=Confidence.LOW,
                ))
                break

    return patterns


def post_mock_signals(
    result: MockResult,
    patterns: Sequence[ErrorPattern],
    policy: RevisionPolicyConfig | None = None,
) -> list[AdaptationSignal]:
    """What the mock suggests should happen next.

    Suggestions to Phase 4, which owns the time and decides what fits. Nothing
    here schedules anything or claims the student will do better next time.
    """
    del policy
    signals: list[AdaptationSignal] = []

    for topic in result.topic_performance:
        if not topic.max_score or topic.topic_uuid is None:
            continue
        share = topic.raw_score / topic.max_score
        if share < 0.5:
            signals.append(AdaptationSignal(
                signal_type=SignalType.TARGETED_PRACTICE,
                topic_uuid=topic.topic_uuid,
                urgency=round(0.9 - share / 2, 4),
                note="answered poorly in the mock",
            ))
        elif share >= 0.85:
            signals.append(AdaptationSignal(
                signal_type=SignalType.REDUCE_REPETITION,
                topic_uuid=topic.topic_uuid,
                urgency=0.3,
                note="answered well in the mock",
            ))

    codes = {p.code for p in patterns}
    if "application_gap" in codes:
        for topic in result.topic_performance:
            if topic.topic_uuid is None:
                continue
            signals.append(AdaptationSignal(
                signal_type=SignalType.TRANSFER_PRACTICE,
                topic_uuid=topic.topic_uuid,
                urgency=0.7,
                note="recall is stronger than application",
            ))
            break

    if "repeated_misconception" in codes:
        for topic in result.topic_performance:
            if topic.topic_uuid is None:
                continue
            signals.append(AdaptationSignal(
                signal_type=SignalType.MISCONCEPTION_REPAIR,
                topic_uuid=topic.topic_uuid,
                misconception_codes=list(result.misconception_codes),
                urgency=0.85,
                note="the same misunderstanding appeared more than once",
            ))
            break

    for topic in result.topic_performance:
        if topic.topic_uuid is None:
            continue
        signals.append(AdaptationSignal(
            signal_type=SignalType.POST_MOCK_REPAIR,
            topic_uuid=topic.topic_uuid,
            urgency=0.5,
            note="review the answers from this mock",
        ))
        break

    signals.sort(key=lambda s: s.urgency, reverse=True)
    return signals


def rescore(
    result: MockResult, newly_invalidated: Sequence[UUID]
) -> MockResult:
    """Recompute a mock's totals after a question is withdrawn.

    The denominator changes rather than the student losing a mark. The original
    result is not mutated - a caller comparing before and after has both, which
    is the point of keeping an audit trail instead of a current value.
    """
    if not newly_invalidated:
        return result

    removed = set(newly_invalidated)
    kept = [t for t in result.topic_performance if t.topic_uuid not in removed]
    raw = sum(t.raw_score for t in kept)
    maximum = sum(t.max_score for t in kept)

    return result.model_copy(update={
        "raw_score": round(raw, 4),
        "max_score": round(maximum, 4),
        "valid_question_count": max(0, result.valid_question_count - len(removed)),
        "invalidated_question_count": result.invalidated_question_count + len(removed),
        "topic_performance": kept,
    })
