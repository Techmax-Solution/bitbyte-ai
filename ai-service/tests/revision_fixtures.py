"""Courses at different stages of preparation.

Built from real Phase 8 mastery snapshots rather than hand-written ones, so a
change to how mastery is computed breaks these tests rather than leaving them
passing against a shape the live path no longer produces.

Time is fixed. The difference between "assessed last week" and "assessed in
March" is most of what readiness measures, and a fixture built on `now()` cannot
express it reproducibly.
"""

from __future__ import annotations

from datetime import date, timedelta
from uuid import UUID, uuid4

from app.assessments.schemas import (
    Difficulty,
    Question,
    QuestionEvaluation,
    QuestionType,
    SkillType,
)
from app.mastery.engine import estimate as mastery_estimate
from app.mastery.schemas import TopicMasterySnapshot
from app.revision.schemas import MockMode, MockResult, TopicMockPerformance
from app.revision.service import CourseExamContext
from app.tutor.schemas import CorrectnessState
from tests.mastery_fixtures import (
    BASE_TIME,
    COURSE,
    STUDENT,
    flashcard_event,
    hint_dependent_success,
    normalised,
    quiz_event,
    rapid_easy_success,
    repeated_misconception,
    spaced_varied_success,
    sustained_mastery,
)

NOW = BASE_TIME
EXAM_TOPICS = [UUID(int=100 + i) for i in range(4)]
TITLES = ["SQL Joins", "Normalization", "Transactions", "Indexing"]


def exam_on(days_from_now: int) -> date:
    return (NOW + timedelta(days=days_from_now)).date()


def snapshot_for(
    topic_uuid: UUID, evidence, title: str = ""
) -> TopicMasterySnapshot:
    """A real Phase 8 snapshot, computed the way production computes one."""
    return mastery_estimate(
        evidence, topic_uuid, STUDENT, COURSE, topic_title=title, now=NOW
    )


# --- topic shapes -----------------------------------------------------------------


def strong_topic(topic_uuid: UUID, title: str = "SQL Joins"):
    """Varied, independent, applied, spread over weeks."""
    return snapshot_for(topic_uuid, sustained_mastery(), title)


def developing_topic(topic_uuid: UUID, title: str = "Normalization"):
    """Correct throughout, all in one sitting, all recognition."""
    return snapshot_for(topic_uuid, rapid_easy_success(), title)


def weak_topic(topic_uuid: UUID, title: str = "Indexing"):
    """A recurring confusion, unrepaired."""
    return snapshot_for(topic_uuid, repeated_misconception(), title)


def unassessed_topic(topic_uuid: UUID, title: str = "Transactions"):
    """Nobody has asked. Not a low score - an absence."""
    return snapshot_for(topic_uuid, [], title)


def stale_strong_topic(topic_uuid: UUID, title: str = "SQL Joins"):
    """Was strong, and nothing has touched it for two months."""
    return snapshot_for(
        topic_uuid,
        normalised(
            *[
                quiz_event(correct=True, days_ago=d, skill_type=s, difficulty=df)
                for d, s, df in (
                    (75, "recall", "easy"),
                    (72, "understanding", "medium"),
                    (68, "application", "hard"),
                    (64, "application", "medium"),
                    (60, "analysis", "hard"),
                )
            ],
            flashcard_event(rating="good", days_ago=62, elapsed_hours=168.0),
        ),
        title,
    )


def hint_dependent_topic(topic_uuid: UUID, title: str = "Transactions"):
    """Almost always right, almost always after help."""
    return snapshot_for(topic_uuid, hint_dependent_success(), title)


def recall_only_topic(topic_uuid: UUID, title: str = "Normalization"):
    """Reliable recall across days, nothing applied."""
    return snapshot_for(
        topic_uuid,
        normalised(
            *[
                quiz_event(correct=True, days_ago=d, skill_type="recall")
                for d in (12, 9, 6, 3, 1)
            ]
        ),
        title,
    )


def cumulative_topic(topic_uuid: UUID, title: str = "SQL Joins"):
    """Varied evidence across sources and skills."""
    return snapshot_for(topic_uuid, spaced_varied_success(), title)


# --- whole courses ----------------------------------------------------------------


def context(
    days_to_exam: int | None = 10,
    coverage: dict[UUID, str] | None = None,
    topics: list[UUID] | None = None,
    available_minutes: int | None = None,
    archived: bool = False,
    student_initiated: bool = False,
) -> CourseExamContext:
    return CourseExamContext(
        course_uuid=COURSE,
        course_title="Database Systems",
        topic_uuids=topics or EXAM_TOPICS,
        coverage_by_topic=coverage or {},
        assessment_uuid=UUID(int=9001),
        assessment_title="Final examination",
        assessment_date=exam_on(days_to_exam) if days_to_exam is not None else None,
        assessment_archived=archived,
        timezone="Africa/Accra",
        available_minutes=available_minutes,
        student_initiated_revision=student_initiated,
    )


def well_prepared_course() -> list[TopicMasterySnapshot]:
    """Every topic assessed, varied, recent, independent."""
    return [
        cumulative_topic(EXAM_TOPICS[0], TITLES[0]),
        strong_topic(EXAM_TOPICS[1], TITLES[1]),
        cumulative_topic(EXAM_TOPICS[2], TITLES[2]),
        strong_topic(EXAM_TOPICS[3], TITLES[3]),
    ]


def half_assessed_course() -> list[TopicMasterySnapshot]:
    """Strong on what was covered, nothing at all on the rest."""
    return [
        strong_topic(EXAM_TOPICS[0], TITLES[0]),
        cumulative_topic(EXAM_TOPICS[1], TITLES[1]),
        unassessed_topic(EXAM_TOPICS[2], TITLES[2]),
        unassessed_topic(EXAM_TOPICS[3], TITLES[3]),
    ]


def mixed_course() -> list[TopicMasterySnapshot]:
    """One of each: strong, developing, unassessed, weak."""
    return [
        strong_topic(EXAM_TOPICS[0], TITLES[0]),
        developing_topic(EXAM_TOPICS[1], TITLES[1]),
        unassessed_topic(EXAM_TOPICS[2], TITLES[2]),
        weak_topic(EXAM_TOPICS[3], TITLES[3]),
    ]


def stale_course() -> list[TopicMasterySnapshot]:
    """Historically good, untouched for two months."""
    return [
        stale_strong_topic(uuid, title)
        for uuid, title in zip(EXAM_TOPICS, TITLES, strict=True)
    ]


def hint_dependent_course() -> list[TopicMasterySnapshot]:
    return [
        hint_dependent_topic(uuid, title)
        for uuid, title in zip(EXAM_TOPICS, TITLES, strict=True)
    ]


def recall_only_course() -> list[TopicMasterySnapshot]:
    return [
        recall_only_topic(uuid, title)
        for uuid, title in zip(EXAM_TOPICS, TITLES, strict=True)
    ]


def full_coverage() -> dict[UUID, str]:
    return dict.fromkeys(EXAM_TOPICS, "adequate")


def partial_coverage() -> dict[UUID, str]:
    """Two of four topics have no usable material."""
    return {
        EXAM_TOPICS[0]: "adequate",
        EXAM_TOPICS[1]: "adequate",
        EXAM_TOPICS[2]: "missing",
        EXAM_TOPICS[3]: "mention_only",
    }


def thin_coverage() -> dict[UUID, str]:
    """Only one topic of four is teachable."""
    return {
        EXAM_TOPICS[0]: "adequate",
        EXAM_TOPICS[1]: "missing",
        EXAM_TOPICS[2]: "missing",
        EXAM_TOPICS[3]: "missing",
    }


# --- mocks ------------------------------------------------------------------------


def mock_question(
    topic_uuid: UUID,
    title: str = "",
    skill: SkillType = SkillType.UNDERSTANDING,
    difficulty: Difficulty = Difficulty.MEDIUM,
    question_type: QuestionType = QuestionType.MULTIPLE_CHOICE,
) -> Question:
    return Question(
        course_uuid=COURSE,
        topic_uuid=topic_uuid,
        topic_title=title,
        question_type=question_type,
        prompt="What does this do?",
        expected_answer="the documented behaviour",
        skill_type=skill,
        difficulty=difficulty,
        max_score=1.0,
    )


def evaluation_for(
    question: Question, correct: bool = True, hint: bool = False
) -> QuestionEvaluation:
    return QuestionEvaluation(
        question_uuid=question.uuid,
        attempt_uuid=uuid4(),
        correctness=(
            CorrectnessState.CORRECT if correct else CorrectnessState.INCORRECT
        ),
        raw_score=1.0 if correct else 0.0,
        max_score=1.0,
        hint_used=hint,
        evaluated_at=NOW,
    )


def mock_result(
    share: float = 0.8,
    scope_coverage: float = 1.0,
    mode: MockMode = MockMode.TIMED,
    topics: list[UUID] | None = None,
) -> MockResult:
    """A finished mock, described directly for readiness tests."""
    covered = topics or EXAM_TOPICS
    per_topic = 4
    performance = [
        TopicMockPerformance(
            topic_uuid=uuid,
            title=TITLES[i] if i < len(TITLES) else "",
            questions=per_topic,
            correct=round(per_topic * share),
            raw_score=round(per_topic * share, 4),
            max_score=float(per_topic),
        )
        for i, uuid in enumerate(covered)
    ]
    total = float(per_topic * len(covered))
    return MockResult(
        mock_uuid=uuid4(),
        attempt_uuid=uuid4(),
        student_uuid=STUDENT,
        course_uuid=COURSE,
        mode=mode,
        raw_score=round(total * share, 4),
        max_score=total,
        question_count=int(total),
        valid_question_count=int(total),
        scope_coverage=scope_coverage,
        hint_count=0 if mode is not MockMode.GUIDED else 6,
        independent=mode is not MockMode.GUIDED,
        topic_performance=performance,
        completed_at=NOW,
    )
