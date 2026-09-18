"""What the planner chooses, and why.

Capacity tests prove a mission fits. These prove it is worth doing: that
urgency, prerequisites, coverage and the student's own wishes move the plan in
the directions they should, and that nothing moves it further than it deserves.
"""

from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

from app.planning.activities import (
    choose_activity_type,
    generate_candidates,
)
from app.planning.mission import compose
from app.planning.schemas import (
    ActivityType,
    Assessment,
    CourseSnapshot,
    DayAvailability,
    MasteryState,
    PlanningSnapshot,
    ReasonCode,
    StudentAvailability,
    StudentOverride,
    TopicSnapshot,
)
from app.planning.scoring import build_contexts, score_topic

MONDAY = date(2026, 9, 21)
STUDENT = uuid4()


def topic(title: str, sequence: int = 0, coverage: str = "adequate", **kwargs):
    return TopicSnapshot(
        uuid=uuid4(), title=title, sequence=sequence, coverage_status=coverage, **kwargs
    )


def course(title: str, topics=None, exam_in_days=None, **kwargs) -> CourseSnapshot:
    assessments = []
    if exam_in_days is not None:
        assessments.append(
            Assessment(
                uuid=uuid4(),
                title=f"{title} exam",
                on_date=MONDAY + timedelta(days=exam_in_days),
                weight=kwargs.pop("weight", None),
            )
        )
    return CourseSnapshot(
        uuid=uuid4(),
        title=title,
        map_confirmed=True,
        topics=topics if topics is not None else [topic(f"{title} topic")],
        assessments=assessments,
        **kwargs,
    )


def snapshot(courses, minutes: int = 120, **kwargs) -> PlanningSnapshot:
    return PlanningSnapshot(
        student_uuid=STUDENT,
        timezone="Africa/Accra",
        for_date=MONDAY,
        availability=StudentAvailability(
            weekly=[DayAvailability(weekday=d, minutes=minutes) for d in (0, 2, 4)]
        ),
        courses=courses,
        **kwargs,
    )


def score_of(course_obj: CourseSnapshot, topic_obj: TopicSnapshot, snap=None) -> float:
    snap = snap or snapshot([course_obj])
    contexts = build_contexts(course_obj, MONDAY)
    return score_topic(contexts[topic_obj.uuid], snap, MONDAY).total


def minutes_by_course(mission) -> dict:
    totals: dict = {}
    for activity in mission.activities:
        totals[activity.course_title] = (
            totals.get(activity.course_title, 0) + activity.estimated_minutes
        )
    return totals


# --- TEST 4: urgency raises priority ----------------------------------------------


def test_a_near_exam_outranks_a_distant_one() -> None:
    soon_topic, later_topic = topic("Soon"), topic("Later")
    soon = course("Soon", [soon_topic], exam_in_days=3)
    later = course("Later", [later_topic], exam_in_days=30)

    assert score_of(soon, soon_topic) > score_of(later, later_topic)


def test_a_weak_course_competes_with_a_slightly_nearer_strong_one() -> None:
    """Proximity must not simply win.

    The specification is explicit: a course with the nearest exam and good
    coverage does not deserve every minute over one with a slightly later exam
    and a real gap. Urgency saturates so coverage can decide between them.
    """
    covered_topic = topic(
        "Covered", coverage="strong", mastery_state=MasteryState.SECURE
    )
    gap_topic = topic("Gap", coverage="limited")
    nearest = course("Nearest", [covered_topic], exam_in_days=5)
    weaker = course("Weaker", [gap_topic], exam_in_days=7)

    mission = compose(
        snapshot([nearest, weaker]),
        generate_candidates(snapshot([nearest, weaker]), MONDAY),
        MONDAY,
    )

    assert score_of(weaker, gap_topic) > score_of(nearest, covered_topic)
    assert len(mission.course_uuids) >= 1


# --- TEST 5: several urgent courses share one budget -------------------------------


def test_three_urgent_exams_share_the_evening_rather_than_each_taking_it() -> None:
    courses = [
        course("A", exam_in_days=3),
        course("B", exam_in_days=4),
        course("C", exam_in_days=5),
    ]
    snap = snapshot(courses)

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert mission.total_committed_minutes <= 120
    assert max(minutes_by_course(mission).values()) < 120


def test_one_course_cannot_take_the_whole_session() -> None:
    """A per-course ceiling, so genuinely due work elsewhere is still seen."""
    urgent = course(
        "Urgent", [topic(f"Topic {i}", sequence=i) for i in range(8)], exam_in_days=2
    )
    quiet = course("Quiet", exam_in_days=25)
    snap = snapshot([urgent, quiet])

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)
    per_course = minutes_by_course(mission)

    assert per_course.get("Urgent", 0) <= 120 * 0.6 + 1


# --- TEST 12 and 13: prerequisites -------------------------------------------------


def test_a_topic_is_not_studied_before_the_one_it_depends_on() -> None:
    """Foundations first, and only the foundation.

    Offering both puts the advanced topic in tonight's session alongside the
    thing it depends on, and ordering cannot save that: whichever comes second
    was meant to come first for somebody. The blocked topic waits and returns
    once its prerequisite is done.
    """
    foundation = topic("Functional Dependencies", sequence=0)
    advanced = topic("Normalization", sequence=1)
    advanced.prerequisite_topic_uuids = [foundation.uuid]

    dependent_course = course("Databases", [foundation, advanced], exam_in_days=14)
    snap = snapshot([dependent_course])

    assert build_contexts(dependent_course, MONDAY)[advanced.uuid].is_blocked

    scheduled = [a.topic_uuid for a in generate_candidates(snap, MONDAY)]
    assert foundation.uuid in scheduled
    assert advanced.uuid not in scheduled


def test_a_blocked_topic_returns_once_its_foundation_is_done() -> None:
    foundation = topic("Functional Dependencies", sequence=0, is_completed=True)
    advanced = topic("Normalization", sequence=1)
    advanced.prerequisite_topic_uuids = [foundation.uuid]

    snap = snapshot([course("Databases", [foundation, advanced], exam_in_days=14)])

    scheduled = [a.topic_uuid for a in generate_candidates(snap, MONDAY)]
    assert advanced.uuid in scheduled


def test_a_blocked_topic_is_still_shown_on_the_roadmap() -> None:
    """Held back from tonight is not the same as hidden.

    The roadmap says it is coming and why it cannot happen yet, which is what
    stops "not tonight" reading as "not on your course".
    """
    from app.planning.roadmap import build_roadmap

    foundation = topic("Functional Dependencies", sequence=0)
    advanced = topic("Normalization", sequence=1)
    advanced.prerequisite_topic_uuids = [foundation.uuid]
    dependent_course = course("Databases", [foundation, advanced], exam_in_days=14)

    roadmap = build_roadmap(dependent_course, snapshot([dependent_course]), MONDAY)
    item = next(i for i in roadmap.items if i.topic_uuid == advanced.uuid)

    assert item.is_blocked
    assert "earlier topic" in item.blocked_reason


def test_the_roadmap_puts_a_foundation_before_what_it_blocks() -> None:
    from app.planning.roadmap import build_roadmap

    foundation = topic("Functional Dependencies", sequence=5)
    advanced = topic("Normalization", sequence=1)
    advanced.prerequisite_topic_uuids = [foundation.uuid]
    dependent_course = course("Databases", [advanced, foundation], exam_in_days=14)

    roadmap = build_roadmap(dependent_course, snapshot([dependent_course]), MONDAY)
    order = [i.topic_uuid for i in roadmap.items]

    # Course sequence puts Normalization first; the dependency graph overrules it.
    assert order.index(foundation.uuid) < order.index(advanced.uuid)


def test_a_topic_blocking_several_others_outranks_one_blocking_none() -> None:
    """Unblocking a course is worth more than studying in order."""
    blocker = topic("Foundations", sequence=0)
    isolated = topic("Standalone", sequence=0)
    dependents = [topic(f"Dependent {i}", sequence=i + 1) for i in range(3)]
    for dependent in dependents:
        dependent.prerequisite_topic_uuids = [blocker.uuid]

    blocking_course = course("Blocking", [blocker, *dependents], exam_in_days=14)
    flat_course = course("Flat", [isolated], exam_in_days=14)

    assert score_of(blocking_course, blocker) > score_of(flat_course, isolated)


def test_an_inferred_dependency_moves_the_plan_less_than_a_stated_one() -> None:
    """A guess must not reorder revision as firmly as a sentence in the notes."""

    def build(evidence: str) -> float:
        foundation = topic("Foundation", sequence=0)
        dependent = topic("Dependent", sequence=1)
        dependent.prerequisite_topic_uuids = [foundation.uuid]
        dependent.prerequisite_evidence = {str(foundation.uuid): evidence}
        built = course("Course", [foundation, dependent], exam_in_days=14)
        return score_of(built, dependent)

    assert build("explicit") > build("structural") > build("inferred")


# --- TEST 14 and 15: coverage governs what can be taught ---------------------------


def test_a_topic_with_no_material_becomes_a_request_for_material() -> None:
    """The line Phases 1 to 3 exist to hold.

    Scheduling a lesson here would mean generating content with no source
    behind it, in the one place the student is least able to notice.
    """
    uncovered = topic("Multiplication", coverage="missing")
    maths = course("Mathematics", [uncovered], exam_in_days=10)
    contexts = build_contexts(maths, MONDAY)

    assert choose_activity_type(contexts[uncovered.uuid]) is (
        ActivityType.COVERAGE_RECOVERY
    )


def test_mention_only_coverage_is_not_treated_as_teaching_material() -> None:
    mentioned = topic("Multiplication", coverage="mention_only")
    maths = course("Mathematics", [mentioned], exam_in_days=10)
    contexts = build_contexts(maths, MONDAY)

    assert not contexts[mentioned.uuid].is_teachable
    assert choose_activity_type(contexts[mentioned.uuid]) is (
        ActivityType.COVERAGE_RECOVERY
    )


def test_a_material_request_is_never_counted_as_study_time() -> None:
    uncovered = topic("Multiplication", coverage="missing")
    snap = snapshot([course("Mathematics", [uncovered], exam_in_days=8)])

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)
    recovery = [a for a in mission.activities if a.is_coverage_recovery]

    assert recovery
    assert all(
        a.coverage_context and not a.coverage_context.is_teachable for a in recovery
    )
    assert ReasonCode.NO_COVERAGE in recovery[0].reason_codes


def test_a_material_request_never_opens_a_session() -> None:
    """Asking someone to go and find a PDF is a chore, not a way to start."""
    snap = snapshot(
        [
            course(
                "Maths", [topic("Multiplication", coverage="missing")], exam_in_days=2
            ),
            course("Databases", [topic("SQL Joins")], exam_in_days=20),
        ]
    )

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert not mission.activities[0].is_coverage_recovery


def test_thin_material_is_offered_as_review_not_a_full_lesson() -> None:
    thin = topic("Sparse", coverage="limited")
    contexts = build_contexts(course("Course", [thin], exam_in_days=14), MONDAY)

    assert choose_activity_type(contexts[thin.uuid]) is ActivityType.REVIEW_TOPIC


# --- TEST 16: the student's own choice ---------------------------------------------


def test_an_explicit_choice_wins() -> None:
    wanted_topic = topic("Wanted")
    wanted = course("Wanted", [wanted_topic], exam_in_days=30)
    urgent = course("Urgent", exam_in_days=2)
    snap = snapshot([urgent, wanted], override=StudentOverride(course_uuid=wanted.uuid))

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert mission.activities[0].course_uuid == wanted.uuid
    assert ReasonCode.STUDENT_SELECTED in mission.activities[0].reason_codes


# --- TEST 17: starvation --------------------------------------------------------


def test_a_long_neglected_course_rises_on_its_own_account() -> None:
    neglected_topic = topic("Neglected")
    recent_topic = topic("Recent")
    neglected = course(
        "Neglected",
        [neglected_topic],
        exam_in_days=25,
        last_studied_at=datetime(2026, 9, 1, tzinfo=UTC),
    )
    recent = course(
        "Recent",
        [recent_topic],
        exam_in_days=25,
        last_studied_at=datetime(2026, 9, 20, tzinfo=UTC),
    )

    assert score_of(neglected, neglected_topic) > score_of(recent, recent_topic)


def test_a_brand_new_account_is_not_described_as_neglected() -> None:
    """Never studied is not the same as left alone.

    Firing starvation on every activity of a new account makes the reason code
    mean nothing at exactly the moment a student is deciding whether to trust
    the explanations.
    """
    snap = snapshot([course(f"Course {i}", exam_in_days=15) for i in range(4)])

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert not any(
        ReasonCode.COURSE_STARVATION_PROTECTION in a.reason_codes
        for a in mission.activities
    )


# --- TEST 22: fragmentation --------------------------------------------------------


def test_a_session_is_not_split_across_every_course() -> None:
    """Six ten-minute switches is a high-scoring plan and a bad evening."""
    snap = snapshot([course(f"Course {i}", exam_in_days=10 + i) for i in range(7)])

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert len(mission.course_uuids) <= 4


def test_activities_from_one_course_stay_together() -> None:
    multi = course(
        "Databases",
        [topic("SQL Joins", 0), topic("Indexes", 1), topic("Transactions", 2)],
        exam_in_days=6,
    )
    other = course("Networks", exam_in_days=8)
    snap = snapshot([multi, other])

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)
    order = [a.course_uuid for a in mission.activities]

    # Each course occupies one contiguous run.
    assert len(order) == len(
        [i for i, uuid in enumerate(order) if i == 0 or order[i - 1] != uuid]
    ) + (len(order) - len(set(order)))


# --- reason codes ------------------------------------------------------------------


def test_every_selected_activity_can_be_explained() -> None:
    """Invariant 6. An unexplained recommendation is one nobody can question."""
    snap = snapshot(
        [
            course("A", [topic("T1", coverage="missing")], exam_in_days=4),
            course("B", [topic("T2", retrieval_due=True)], exam_in_days=12),
            course("C", exam_in_days=30),
        ]
    )

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert mission.activities
    assert all(a.reason_codes for a in mission.activities)


def test_a_review_is_not_labelled_as_a_new_topic() -> None:
    snap = snapshot(
        [course("Networks", [topic("Routing", retrieval_due=True)], exam_in_days=20)]
    )

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)
    activity = mission.activities[0]

    assert activity.activity_type is not ActivityType.LEARN_NEW_TOPIC
    assert ReasonCode.PLANNED_NEW_TOPIC not in activity.reason_codes


def test_due_retrieval_is_scheduled_alongside_new_learning() -> None:
    """Knowledge already built is cheap to keep and expensive to rebuild."""
    due = topic("Routing", retrieval_due=True, retrieval_priority=0.9)
    snap = snapshot(
        [
            course("Networks", [due], exam_in_days=25),
            course("Databases", [topic("SQL Joins")], exam_in_days=25),
        ]
    )

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert due.uuid in [a.topic_uuid for a in mission.activities]


# --- completed work --------------------------------------------------------------


def test_a_completed_topic_is_not_scheduled_again() -> None:
    """Invariant 3: finished work does not reappear without a review reason."""
    done = topic("Done", is_completed=True)
    snap = snapshot([course("Course", [done], exam_in_days=10)])

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert done.uuid not in [a.topic_uuid for a in mission.activities]


def test_a_completed_topic_returns_when_review_falls_due() -> None:
    due = topic("Done", is_completed=True, retrieval_due=True, retrieval_priority=0.8)
    snap = snapshot([course("Course", [due], exam_in_days=10)])

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert due.uuid in [a.topic_uuid for a in mission.activities]


def test_strong_mastery_shortens_rather_than_repeats_a_session() -> None:
    strong = topic("Known", retrieval_due=True, mastery_state=MasteryState.STRONG)
    weak = topic("Shaky", retrieval_due=True, mastery_state=MasteryState.EMERGING)
    contexts = build_contexts(course("Course", [strong, weak], exam_in_days=14), MONDAY)

    from app.planning.activities import estimate_minutes

    strong_minutes = estimate_minutes(
        choose_activity_type(contexts[strong.uuid]), contexts[strong.uuid]
    )
    weak_minutes = estimate_minutes(
        choose_activity_type(contexts[weak.uuid]), contexts[weak.uuid]
    )

    assert strong_minutes < weak_minutes


# --- TEST 10 and 11: assessment dates ----------------------------------------------


def test_a_course_with_no_exam_date_still_gets_planned() -> None:
    snap = snapshot([course("Ungraded", [topic("Topic")])])

    mission = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert mission.activities


def test_a_past_exam_date_is_not_planned_towards() -> None:
    past = course("Finished", [topic("Topic")], exam_in_days=-4)
    contexts = build_contexts(past, MONDAY)
    context = contexts[past.topics[0].uuid]

    assert context.nearest_assessment is None
    assert context.days_to_assessment is None


def test_a_nearer_second_assessment_takes_over_from_a_distant_first() -> None:
    subject = topic("Topic")
    multi = CourseSnapshot(
        uuid=uuid4(),
        title="Multi",
        map_confirmed=True,
        topics=[subject],
        assessments=[
            Assessment(
                uuid=uuid4(), title="Final", on_date=MONDAY + timedelta(days=40)
            ),
            Assessment(uuid=uuid4(), title="Quiz", on_date=MONDAY + timedelta(days=4)),
        ],
    )

    context = build_contexts(multi, MONDAY)[subject.uuid]

    assert context.nearest_assessment.title == "Quiz"
    assert context.days_to_assessment == 4


# --- TEST 20: stability ------------------------------------------------------------


def test_nothing_changing_means_the_mission_does_not_change() -> None:
    """Plan stability is what makes a plan worth following."""
    snap = snapshot([course(f"Course {i}", exam_in_days=8 + i) for i in range(5)])

    first = compose(snap, generate_candidates(snap, MONDAY), MONDAY)
    second = compose(snap, generate_candidates(snap, MONDAY), MONDAY)

    assert [a.topic_uuid for a in first.activities] == [
        a.topic_uuid for a in second.activities
    ]
    assert first.planned_minutes == second.planned_minutes
