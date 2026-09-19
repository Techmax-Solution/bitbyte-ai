"""Evidence, built the way the three emitting phases build it.

These construct real `EvidenceEventProposal` objects and put them through the
real normaliser, rather than hand-building `LearningEvidence`. That is the whole
point: if Phase 6 changes where it records elapsed hours, or Phase 7 renames a
skill type, these fixtures break and the mastery tests fail. Fixtures that
bypassed normalisation would keep passing while the live path silently stopped
reading anything.

Time is explicit everywhere. `BASE_TIME` is fixed, and every event is placed
relative to it, because the difference between "answered again five minutes
later" and "remembered a week later" is the single most informative thing in
this model and a fixture built on `now()` cannot express it reproducibly.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from app.mastery.normalize import normalize_all
from app.mastery.schemas import LearningEvidence
from app.tutor.schemas import (
    CorrectnessState,
    EvidenceEventProposal,
    EvidenceSource,
    EvidenceStrength,
    HintLevel,
    InteractionType,
    LearningEvidenceType,
)

# A fixed Wednesday. Everything is placed relative to it.
BASE_TIME = datetime(2026, 3, 11, 9, 0, tzinfo=UTC)

STUDENT = UUID("11111111-1111-1111-1111-111111111111")
COURSE = UUID("22222222-2222-2222-2222-222222222222")
TOPIC = UUID("33333333-3333-3333-3333-333333333333")


def at(days: float = 0.0, hours: float = 0.0) -> datetime:
    """A moment relative to the fixed base time."""
    return BASE_TIME + timedelta(days=days, hours=hours)


def quiz_event(
    correct: bool = True,
    days_ago: float = 0.0,
    difficulty: str = "medium",
    skill_type: str = "understanding",
    hint: HintLevel = HintLevel.NONE,
    attempts: int = 1,
    score: float | None = None,
    max_score: float | None = None,
    misconceptions: list[str] | None = None,
    validity: str = "valid",
    quality: str = "high",
    source_quality: str = "high",
    subskill: str = "",
    question_type: str = "multiple_choice",
    source: EvidenceSource = EvidenceSource.TOPIC_QUIZ,
    topic_uuid: UUID | None = None,
    uuid: UUID | None = None,
) -> EvidenceEventProposal:
    """One marked quiz answer, as Phase 7 emits it."""
    correctness = (
        CorrectnessState.CORRECT if correct else CorrectnessState.INCORRECT
    )
    if score is not None:
        correctness = (
            CorrectnessState.CORRECT
            if score == max_score
            else CorrectnessState.PARTIALLY_CORRECT
            if score
            else CorrectnessState.INCORRECT
        )

    return EvidenceEventProposal(
        uuid=uuid or uuid4(),
        student_uuid=STUDENT,
        course_uuid=COURSE,
        topic_uuid=topic_uuid or TOPIC,
        session_uuid=uuid4(),
        quiz_uuid=uuid4(),
        question_uuid=uuid4(),
        evidence_type=LearningEvidenceType.QUIZ_RESPONSE,
        evidence_source=source,
        correctness=correctness,
        strength=EvidenceStrength.STRONG if correct else EvidenceStrength.WEAK,
        difficulty=difficulty,
        skill_type=skill_type,
        hint_level=hint,
        attempt_count=attempts,
        independent=hint is HintLevel.NONE,
        score=score if score is not None else (1.0 if correct else 0.0),
        max_score=max_score if max_score is not None else 1.0,
        misconception_codes=misconceptions or [],
        source_quality=source_quality,
        quality_confidence=quality,
        validity=validity,
        occurred_at=at(days=-days_ago),
        metadata={"subskill": subskill, "question_type": question_type},
    )


def lesson_event(
    correct: bool = True,
    days_ago: float = 0.0,
    hint: HintLevel = HintLevel.NONE,
    attempts: int = 1,
    evidence_type: LearningEvidenceType = LearningEvidenceType.RECALL_RESPONSE,
    interaction: InteractionType = InteractionType.SHORT_ANSWER,
    misconceptions: list[str] | None = None,
    subskill: str = "",
    uuid: UUID | None = None,
) -> EvidenceEventProposal:
    """One answer inside a guided lesson, as Phase 5 emits it."""
    return EvidenceEventProposal(
        uuid=uuid or uuid4(),
        student_uuid=STUDENT,
        course_uuid=COURSE,
        topic_uuid=TOPIC,
        session_uuid=uuid4(),
        step_uuid=uuid4(),
        evidence_type=evidence_type,
        evidence_source=EvidenceSource.LESSON_KNOWLEDGE_CHECK,
        interaction_type=interaction,
        correctness=(
            CorrectnessState.CORRECT if correct else CorrectnessState.INCORRECT
        ),
        strength=EvidenceStrength.WEAK,
        difficulty="standard",
        hint_level=hint,
        attempt_count=attempts,
        independent=hint is HintLevel.NONE,
        misconception_codes=misconceptions or [],
        occurred_at=at(days=-days_ago),
        metadata={"subskill": subskill},
    )


def passive_event(days_ago: float = 0.0) -> EvidenceEventProposal:
    """A step that was read. Activity, not evidence of understanding."""
    return EvidenceEventProposal(
        student_uuid=STUDENT,
        course_uuid=COURSE,
        topic_uuid=TOPIC,
        session_uuid=uuid4(),
        step_uuid=uuid4(),
        evidence_type=LearningEvidenceType.STEP_VIEWED,
        evidence_source=EvidenceSource.LESSON_STEP,
        strength=EvidenceStrength.NONE,
        occurred_at=at(days=-days_ago),
        metadata={"step_type": "explanation"},
    )


def flashcard_event(
    rating: str = "good",
    days_ago: float = 0.0,
    elapsed_hours: float | None = None,
    same_session: bool = False,
    card_type: str = "definition",
    subskill: str = "",
    uuid: UUID | None = None,
) -> EvidenceEventProposal:
    """One card review, as Phase 6 emits it.

    `elapsed_hours` is what separates remembering from relearning, so it is a
    first-class argument rather than something buried in a metadata dict.
    """
    correctness = {
        "again": CorrectnessState.INCORRECT,
        "hard": CorrectnessState.PARTIALLY_CORRECT,
        "good": CorrectnessState.CORRECT,
        "easy": CorrectnessState.CORRECT,
    }[rating]

    return EvidenceEventProposal(
        uuid=uuid or uuid4(),
        student_uuid=STUDENT,
        course_uuid=COURSE,
        topic_uuid=TOPIC,
        session_uuid=uuid4(),
        evidence_type=LearningEvidenceType.FLASHCARD_REVIEW,
        evidence_source=EvidenceSource.FLASHCARD_REVIEW,
        correctness=correctness,
        strength=EvidenceStrength.WEAK,
        difficulty="low_stakes",
        occurred_at=at(days=-days_ago),
        metadata={
            "rating": rating,
            "card_type": card_type,
            "same_session_repeat": str(same_session).lower(),
            "elapsed_hours": (
                f"{elapsed_hours:.2f}" if elapsed_hours is not None else ""
            ),
            "subskill": subskill,
        },
    )


def normalised(*events: EvidenceEventProposal) -> list[LearningEvidence]:
    """Put events through the real normaliser, as production does."""
    return normalize_all(events)


# --- shaped evidence sets for the specification's scenarios ------------------------


def rapid_easy_success(count: int = 10) -> list[LearningEvidence]:
    """Scenario A: many easy questions, all correct, all in one sitting.

    The score this produces is excellent and the evidence is thin: nothing here
    shows the knowledge survived the afternoon.
    """
    return normalised(
        *[
            quiz_event(
                correct=True,
                difficulty="easy",
                skill_type="recall",
                days_ago=0,
                question_type="multiple_choice",
            )
            for _ in range(count)
        ]
    )


def spaced_varied_success() -> list[LearningEvidence]:
    """Scenario B/D: varied work, unaided, spread over weeks, with transfer."""
    return normalised(
        quiz_event(correct=True, days_ago=21, skill_type="recall", difficulty="easy"),
        quiz_event(
            correct=True, days_ago=18, skill_type="understanding",
            question_type="short_answer",
        ),
        flashcard_event(rating="good", days_ago=14, elapsed_hours=72.0),
        quiz_event(
            correct=True, days_ago=9, skill_type="application",
            difficulty="hard", question_type="scenario",
        ),
        flashcard_event(rating="good", days_ago=5, elapsed_hours=216.0),
        quiz_event(
            correct=True, days_ago=2, skill_type="application",
            difficulty="medium", question_type="worked",
        ),
        quiz_event(
            correct=True, days_ago=1, skill_type="analysis",
            difficulty="hard", question_type="short_answer",
        ),
    )


def hint_dependent_success() -> list[LearningEvidence]:
    """Scenario C: almost always right, almost always after help."""
    return normalised(
        quiz_event(correct=True, days_ago=10, hint=HintLevel.NONE),
        *[
            lesson_event(
                correct=True,
                days_ago=day,
                hint=HintLevel.STRONGER,
                attempts=2,
            )
            for day in (9, 8, 6, 5, 3, 2, 1)
        ],
        quiz_event(correct=False, days_ago=4),
    )


def strong_then_declining() -> list[LearningEvidence]:
    """Scenario E: a good history followed by a run of recent mistakes."""
    return normalised(
        *[
            quiz_event(
                correct=True, days_ago=day, skill_type="application",
                difficulty="medium", question_type="scenario",
            )
            for day in (40, 36, 30, 25)
        ],
        flashcard_event(rating="good", days_ago=28, elapsed_hours=120.0),
        quiz_event(correct=False, days_ago=3, misconceptions=["confuses_left_join"]),
        quiz_event(correct=False, days_ago=2, misconceptions=["confuses_left_join"]),
        quiz_event(correct=False, days_ago=1),
    )


def repeated_misconception() -> list[LearningEvidence]:
    """Scenario I: the same confusion, three times, unrepaired."""
    return normalised(
        quiz_event(correct=True, days_ago=12),
        quiz_event(
            correct=False, days_ago=8, misconceptions=["confuses_left_and_inner_join"]
        ),
        quiz_event(
            correct=False, days_ago=5, misconceptions=["confuses_left_and_inner_join"]
        ),
        quiz_event(
            correct=False, days_ago=2, misconceptions=["confuses_left_and_inner_join"]
        ),
    )


def resolved_misconception() -> list[LearningEvidence]:
    """Scenario J: the same confusion, then repeated correct answers after it."""
    return normalised(
        quiz_event(
            correct=False, days_ago=20, misconceptions=["confuses_left_and_inner_join"]
        ),
        quiz_event(
            correct=False, days_ago=18, misconceptions=["confuses_left_and_inner_join"]
        ),
        quiz_event(correct=True, days_ago=6, skill_type="application"),
        quiz_event(correct=True, days_ago=3, skill_type="understanding"),
        quiz_event(correct=True, days_ago=1, skill_type="application"),
    )


def inner_join_only() -> list[LearningEvidence]:
    """Scenario H / Test 17: extensive evidence on one corner of a topic."""
    return normalised(
        *[
            quiz_event(
                correct=True,
                days_ago=day,
                subskill="INNER JOIN",
                skill_type="application" if day % 2 else "understanding",
                difficulty="medium",
                question_type="scenario" if day % 2 else "multiple_choice",
            )
            for day in (20, 16, 12, 8, 5, 2)
        ],
        flashcard_event(
            rating="good", days_ago=7, elapsed_hours=96.0, subskill="INNER JOIN"
        ),
    )


def sustained_mastery() -> list[LearningEvidence]:
    """Scenario D at full strength: varied application and delayed retrieval
    over weeks, unaided throughout.

    The profile that should actually reach Strong. Kept distinct from
    `spaced_varied_success`, which is the same shape with less of it and lands
    at Secure - the pair is what demonstrates that the top state is earned by
    volume and breadth rather than by a high accuracy.
    """
    return normalised(
        *[
            quiz_event(
                correct=True, days_ago=days, skill_type=skill,
                difficulty=level, question_type=shape,
            )
            for days, skill, level, shape in (
                (35, "recall", "easy", "multiple_choice"),
                (30, "understanding", "medium", "short_answer"),
                (24, "application", "hard", "scenario"),
                (18, "application", "medium", "worked"),
                (12, "analysis", "hard", "short_answer"),
                (6, "understanding", "medium", "ordering"),
                (2, "application", "hard", "scenario"),
            )
        ],
        flashcard_event(rating="good", days_ago=20, elapsed_hours=168.0),
        flashcard_event(rating="good", days_ago=8, elapsed_hours=288.0),
        lesson_event(
            correct=True,
            days_ago=4,
            evidence_type=LearningEvidenceType.APPLICATION_RESPONSE,
        ),
    )
