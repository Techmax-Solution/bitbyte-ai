"""Whole students, simulated over weeks.

The engine tests check one property at a time. These check that a plausible
history produces a sensible conclusion end to end - which is a different
question, because a model can satisfy every individual rule and still reach
absurd verdicts when the rules combine.

Each scenario is one of the ten in the specification, built from evidence
shaped the way a real student would generate it, and asserted on the whole
outcome: the state, the confidence, and what the system decides to suggest.

The recurring theme is that **the same accuracy means different things**.
Scenario A and Scenario D both answer everything correctly. One of them has
demonstrated understanding and the other has demonstrated an afternoon.
"""

from __future__ import annotations

from uuid import uuid4

from app.mastery import adaptation, transitions
from app.mastery.engine import estimate
from app.mastery.schemas import Confidence, MasteryState, SignalType
from app.mastery.service import TopicContext, course_summary, rebuild, recalculate
from tests.mastery_fixtures import (
    BASE_TIME,
    COURSE,
    STUDENT,
    TOPIC,
    flashcard_event,
    hint_dependent_success,
    inner_join_only,
    normalised,
    quiz_event,
    rapid_easy_success,
    repeated_misconception,
    resolved_misconception,
    spaced_varied_success,
    strong_then_declining,
    sustained_mastery,
)


def mastery(evidence, **kwargs):
    kwargs.setdefault("now", BASE_TIME)
    return estimate(evidence, TOPIC, STUDENT, COURSE, **kwargs)


def signals_for(snapshot, **kwargs):
    return adaptation.for_topic(snapshot, now=BASE_TIME, **kwargs)


def types(signals):
    return {signal.signal_type for signal in signals}


# --- Scenario A: rapid easy success -----------------------------------------------


def test_scenario_a_ten_easy_answers_in_one_sitting():
    """Mastery improves; nothing about it looks durable.

    The evidence is a good afternoon, and the system should say so rather than
    mistaking volume for breadth.
    """
    snapshot = mastery(rapid_easy_success(count=10))

    assert snapshot.state is MasteryState.DEVELOPING
    assert snapshot.confidence is not Confidence.HIGH
    assert snapshot.evidence_summary.distinct_days == 1


def test_scenario_a_asks_for_more_evidence_rather_than_more_teaching():
    """The student may already know this. Testing that is cheaper than
    re-teaching it."""
    snapshot = mastery(rapid_easy_success(count=10))

    assert SignalType.TEACH_FOUNDATION not in types(signals_for(snapshot))


# --- Scenario B: delayed retrieval ------------------------------------------------


def test_scenario_b_spaced_success_beats_the_same_volume_in_one_sitting():
    """The comparison the whole model turns on."""
    spaced = mastery(spaced_varied_success())
    crammed = mastery(rapid_easy_success(count=10))

    assert spaced.state.value > crammed.state.value or spaced.state in {
        MasteryState.SECURE,
        MasteryState.STRONG,
    }
    assert spaced.evidence_summary.delayed_retrieval_events > 0
    assert crammed.evidence_summary.delayed_retrieval_events == 0


def test_scenario_b_reaches_secure_without_reaching_strong():
    """Good, varied, spaced - and not yet enough of it for the top state."""
    snapshot = mastery(spaced_varied_success())

    assert snapshot.state is MasteryState.SECURE


# --- Scenario C: hint dependence --------------------------------------------------


def test_scenario_c_high_accuracy_after_hints_is_not_high_mastery():
    """Accuracy near 90%, independence low.

    Treating this as equivalent to unaided success would tell a student they
    have something they do not yet have.
    """
    snapshot = mastery(hint_dependent_success())

    assert snapshot.state not in {MasteryState.SECURE, MasteryState.STRONG}
    assert snapshot.evidence_summary.hinted_successes > (
        snapshot.evidence_summary.independent_successes
    )


def test_scenario_c_still_credits_the_work_that_was_done():
    """Hinted success is success. Discarding it would teach a student not to
    ask for help."""
    snapshot = mastery(hint_dependent_success())

    assert snapshot.state is not MasteryState.NOT_ENOUGH_EVIDENCE
    assert snapshot.internal_score > 0.4


# --- Scenario D: sustained application --------------------------------------------


def test_scenario_d_varied_application_over_weeks_reaches_strong():
    """The top state is attainable, and this is what it costs."""
    snapshot = mastery(sustained_mastery())

    assert snapshot.state is MasteryState.STRONG
    assert snapshot.confidence is Confidence.HIGH


def test_scenario_d_strong_means_less_work_not_no_work():
    """Strong is a statement about now, and it decays without retrieval."""
    snapshot = mastery(sustained_mastery())
    suggested = types(signals_for(snapshot))

    assert SignalType.STRONG_TOPIC_DEPRIORITIZE in suggested
    assert SignalType.TEACH_FOUNDATION not in suggested


def test_scenario_d_suggests_harder_work_rather_than_repetition():
    snapshot = mastery(sustained_mastery())
    suggested = types(signals_for(snapshot))

    assert SignalType.INCREASE_DIFFICULTY in suggested
    assert SignalType.REDUCE_REPETITION in suggested


# --- Scenario E: recent decline ---------------------------------------------------


def test_scenario_e_a_good_history_with_recent_failures_declines_gradually():
    """Not a collapse. Months of evidence are not undone by a bad week - and a
    bad week is not nothing either."""
    snapshot = mastery(
        strong_then_declining(), previous_state=MasteryState.STRONG
    )

    assert snapshot.state is MasteryState.DEVELOPING
    assert snapshot.state is not MasteryState.EMERGING


def test_scenario_e_explains_the_decline_without_describing_the_student():
    """"Recent evidence was weaker" is a fact about answers.

    "You are getting worse" is a judgement about a person, and not one this
    model is entitled to make.
    """
    snapshot = mastery(
        strong_then_declining(), previous_state=MasteryState.STRONG
    )
    explanation = transitions.explain(snapshot)
    text = explanation.summary.lower()

    for phrase in ("worse", "bad at", "failing", "struggling", "poor"):
        assert phrase not in text


# --- Scenario F: no evidence ------------------------------------------------------


def test_scenario_f_an_untouched_topic_says_nothing_rather_than_zero():
    snapshot = mastery([])

    assert snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE
    assert snapshot.display_score is None


def test_scenario_f_a_cold_start_does_not_assume_weakness():
    """The planner's course sequence decides what happens next, not an
    assumption that an unassessed topic is a weak one."""
    snapshot = mastery([])
    suggested = types(signals_for(snapshot))

    assert suggested == {SignalType.NEEDS_MORE_EVIDENCE}
    assert SignalType.TEACH_FOUNDATION not in suggested


# --- Scenario G: a question is invalidated ----------------------------------------


def test_scenario_g_invalidating_a_question_recomputes_what_it_supported():
    shared = uuid4()
    history = [quiz_event(correct=True, days_ago=d) for d in (8, 6, 4)]

    before = mastery(normalised(*history, quiz_event(correct=True, uuid=shared)))
    after = mastery(
        normalised(
            *history,
            quiz_event(correct=True, uuid=shared, validity="invalid"),
        )
    )

    assert before.evidence_summary.valid_events == 4
    assert after.evidence_summary.valid_events == 3
    assert after.evidence_summary.invalid_events == 1


def test_scenario_g_the_withdrawn_answer_is_kept_in_the_record():
    """Not deleted. A student must be able to see what stopped counting."""
    snapshot = mastery(
        normalised(
            quiz_event(correct=True, days_ago=3),
            quiz_event(correct=True, days_ago=1, validity="invalid"),
        )
    )

    assert any(item.excluded for item in snapshot.contributions)


# --- Scenario H: the course grows -------------------------------------------------


def test_scenario_h_expanding_a_topics_scope_lowers_what_can_be_claimed():
    """The student did nothing. The target moved."""
    narrow = mastery(inner_join_only(), expected_subskills=["INNER JOIN"])
    widened = mastery(
        inner_join_only(),
        expected_subskills=["INNER JOIN", "LEFT JOIN", "RIGHT JOIN"],
        previously_expected_subskills=["INNER JOIN"],
    )

    assert narrow.state is MasteryState.SECURE
    assert widened.state is MasteryState.DEVELOPING


def test_scenario_h_asks_for_evidence_on_the_new_material():
    widened = mastery(
        inner_join_only(),
        expected_subskills=["INNER JOIN", "LEFT JOIN", "RIGHT JOIN"],
        previously_expected_subskills=["INNER JOIN"],
    )
    signals = signals_for(widened)

    assert SignalType.NEEDS_MORE_EVIDENCE in types(signals)
    gap = next(
        signal
        for signal in signals
        if signal.signal_type is SignalType.NEEDS_MORE_EVIDENCE
        and signal.subskills
    )
    assert set(gap.subskills) == {"LEFT JOIN", "RIGHT JOIN"}


# --- Scenario I: a recurring confusion --------------------------------------------


def test_scenario_i_a_repeated_confusion_asks_for_repair():
    snapshot = mastery(repeated_misconception())
    signals = signals_for(snapshot)

    assert SignalType.MISCONCEPTION_REPAIR in types(signals)
    repair = next(
        signal
        for signal in signals
        if signal.signal_type is SignalType.MISCONCEPTION_REPAIR
    )
    assert "confuses_left_and_inner_join" in repair.misconception_codes


def test_scenario_i_does_not_rewrite_the_plan_itself():
    """Phase 8 signals. Phase 4 plans. There is exactly one planning engine."""
    snapshot = mastery(repeated_misconception())
    signals = signals_for(snapshot)

    for signal in signals:
        fields = set(signal.model_dump())
        assert "minutes" not in fields
        assert "scheduled_for" not in fields
        assert "activities" not in fields


# --- Scenario J: the confusion clears ---------------------------------------------


def test_scenario_j_demonstrated_success_resolves_a_confusion():
    snapshot = mastery(resolved_misconception())

    assert not snapshot.unresolved_misconceptions
    assert SignalType.MISCONCEPTION_REPAIR not in types(signals_for(snapshot))


def test_scenario_j_reports_the_resolution_as_a_reason():
    from app.mastery.schemas import ReasonCode

    snapshot = mastery(resolved_misconception())

    assert ReasonCode.MISCONCEPTION_RESOLVED in snapshot.reason_codes


# --- the specific shape: strong recall, weak application --------------------------


def test_strong_recall_without_application_asks_for_transfer_not_reteaching():
    """A common shape that deserves its own response.

    Sending this student back through the basics would waste their time and
    tell them something untrue about what they know.
    """
    snapshot = mastery(
        normalised(
            *[
                quiz_event(correct=True, days_ago=d, skill_type="recall")
                for d in (14, 10, 7, 4, 2)
            ]
        )
    )
    suggested = types(signals_for(snapshot))

    assert SignalType.TRANSFER_PRACTICE in suggested
    assert SignalType.TEACH_FOUNDATION not in suggested


def test_a_genuinely_weak_topic_asks_for_teaching_rather_than_testing():
    snapshot = mastery(
        normalised(
            *[quiz_event(correct=False, days_ago=d) for d in (9, 7, 5, 3, 1)]
        )
    )
    suggested = types(signals_for(snapshot))

    assert SignalType.TEACH_FOUNDATION in suggested
    assert SignalType.SIMPLER_EXPLANATION in suggested


def test_material_that_does_not_cover_the_topic_blocks_everything_else():
    """Nothing can be practised into existence. The answer is more material."""
    snapshot = mastery(rapid_easy_success(count=4))
    signals = signals_for(snapshot, source_coverage_status="missing")

    assert types(signals) == {SignalType.SOURCE_COVERAGE_BLOCK}


# --- prerequisites ----------------------------------------------------------------


def test_a_weak_prerequisite_is_named_instead_of_the_topic_that_exposed_it():
    """More Normalization practice does not fix Functional Dependencies."""
    prerequisite_uuid = uuid4()
    weak_prerequisite = estimate(
        normalised(*[quiz_event(correct=False, days_ago=d) for d in (6, 4, 2)]),
        prerequisite_uuid,
        STUDENT,
        COURSE,
        now=BASE_TIME,
    )
    struggling = mastery(
        normalised(
            *[quiz_event(correct=False, days_ago=d) for d in (5, 3)],
            quiz_event(correct=True, days_ago=1),
        )
    )

    signals = signals_for(
        struggling,
        prerequisites={prerequisite_uuid: weak_prerequisite},
        prerequisite_evidence={prerequisite_uuid: "explicit"},
    )
    prerequisite = next(
        signal
        for signal in signals
        if signal.signal_type is SignalType.PREREQUISITE_REVIEW
    )

    assert prerequisite.target_topic_uuid == prerequisite_uuid


def test_an_inferred_prerequisite_pushes_less_hard_than_a_stated_one():
    """A guess should move a plan less than a fact.

    The course map records how each dependency was established, and that
    difference has to survive into the recommendation.
    """
    prerequisite_uuid = uuid4()
    weak = estimate(
        normalised(*[quiz_event(correct=False, days_ago=d) for d in (6, 4, 2)]),
        prerequisite_uuid,
        STUDENT,
        COURSE,
        now=BASE_TIME,
    )
    struggling = mastery(
        normalised(
            *[quiz_event(correct=False, days_ago=d) for d in (5, 3)],
            quiz_event(correct=True, days_ago=1),
        )
    )

    def urgency(kind: str) -> float:
        signals = signals_for(
            struggling,
            prerequisites={prerequisite_uuid: weak},
            prerequisite_evidence={prerequisite_uuid: kind},
        )
        return next(
            signal.urgency
            for signal in signals
            if signal.signal_type is SignalType.PREREQUISITE_REVIEW
        )

    assert urgency("inferred") < urgency("explicit")


# --- the service layer ------------------------------------------------------------


def context(**kwargs) -> TopicContext:
    kwargs.setdefault("topic_uuid", TOPIC)
    kwargs.setdefault("title", "SQL Joins")
    kwargs.setdefault("course_uuid", COURSE)
    return TopicContext(**kwargs)


def test_a_rebuild_reproduces_what_an_incremental_update_produced():
    """Mandatory, and easy to lose.

    The tempting optimisation is to fold new evidence into an existing score
    without revisiting the old, and it breaks immediately: recency weighting
    means yesterday's evidence is worth something different today.
    """
    events = [
        quiz_event(correct=True, days_ago=10, skill_type="application"),
        quiz_event(correct=False, days_ago=6),
        quiz_event(correct=True, days_ago=2),
    ]

    incremental = recalculate(events, context(), STUDENT, now=BASE_TIME)
    rebuilt = rebuild({TOPIC: events}, [context()], STUDENT, now=BASE_TIME)[0]

    assert incremental.snapshot.state is rebuilt.snapshot.state
    assert incremental.snapshot.internal_score == rebuilt.snapshot.internal_score
    assert (
        incremental.snapshot.evidence_snapshot_hash
        == rebuilt.snapshot.evidence_snapshot_hash
    )


def test_a_first_estimate_is_reported_but_an_empty_one_is_not():
    """Arriving at "not enough evidence" is the starting position, not news."""
    empty = recalculate([], context(), STUDENT, now=BASE_TIME)
    first = recalculate(
        [quiz_event(correct=True, days_ago=d) for d in (3, 1)],
        context(),
        STUDENT,
        now=BASE_TIME,
    )

    assert empty.change is None
    assert first.change is not None


def test_one_flashcard_does_not_trigger_a_replan():
    """Replanning is expensive and unsettling when it happens for no reason a
    student can perceive."""
    previous = recalculate(
        [quiz_event(correct=True, days_ago=d) for d in (6, 4, 2)],
        context(),
        STUDENT,
        now=BASE_TIME,
    )
    after = recalculate(
        [
            *[quiz_event(correct=True, days_ago=d) for d in (6, 4, 2)],
            flashcard_event(rating="easy", days_ago=0),
        ],
        context(previous_snapshot=previous.snapshot),
        STUDENT,
        now=BASE_TIME,
    )

    assert after.replan_recommended is False


def test_a_state_change_does_trigger_a_replan():
    previous = recalculate([], context(), STUDENT, now=BASE_TIME)
    after = recalculate(
        list(sustained_mastery_events()),
        context(previous_snapshot=previous.snapshot),
        STUDENT,
        now=BASE_TIME,
    )

    assert after.change is not None
    assert after.replan_recommended is True


def sustained_mastery_events():
    """The raw events behind the sustained-mastery fixture."""
    return [
        quiz_event(correct=True, days_ago=days, skill_type=skill, difficulty=level)
        for days, skill, level in (
            (30, "recall", "easy"),
            (24, "application", "hard"),
            (18, "application", "medium"),
            (12, "analysis", "hard"),
            (6, "understanding", "medium"),
            (2, "application", "hard"),
        )
    ] + [flashcard_event(rating="good", days_ago=8, elapsed_hours=288.0)]


def test_the_planner_feedback_fills_fields_phase_four_already_declares():
    """Phase 4 was built to accept mastery before Phase 8 existed.

    Filling its existing fields rather than inventing a new shape is what keeps
    there being one contract.
    """
    from app.planning.schemas import TopicSnapshot

    result = recalculate(
        list(sustained_mastery_events()), context(), STUDENT, now=BASE_TIME
    )
    feedback = result.planner_feedback

    assert feedback["mastery_state"] in {state.value for state in MasteryState}
    assert 0.0 <= feedback["mastery_confidence"] <= 1.0

    # The values round-trip into the planner's own model.
    snapshot = TopicSnapshot(
        uuid=TOPIC,
        title="SQL Joins",
        mastery_state=feedback["mastery_state"],
        mastery_confidence=feedback["mastery_confidence"],
    )
    assert snapshot.mastery_state.value == feedback["mastery_state"]


# --- course level -----------------------------------------------------------------


def test_a_course_summary_counts_topics_rather_than_averaging_them():
    """Averaging lets two well-known topics hide four nobody has been asked
    about, and produces something that reads as a grade."""
    snapshots = [
        estimate(sustained_mastery(), uuid4(), STUDENT, COURSE, now=BASE_TIME),
        estimate(rapid_easy_success(), uuid4(), STUDENT, COURSE, now=BASE_TIME),
        estimate([], uuid4(), STUDENT, COURSE, now=BASE_TIME),
        estimate([], uuid4(), STUDENT, COURSE, now=BASE_TIME),
    ]

    summary = course_summary(snapshots, COURSE, "Database Systems")

    assert summary.topic_count == 4
    assert summary.strong_count == 1
    assert summary.developing_count == 1
    assert summary.not_enough_evidence_count == 2
    assert summary.evidence_coverage == 0.5


def test_a_course_summary_is_not_a_predicted_grade():
    summary = course_summary([], COURSE)
    fields = set(summary.model_dump())

    for banned in ("grade", "predicted", "percentage", "average", "gpa"):
        assert not any(banned in name for name in fields)


def test_a_course_with_no_evidence_reports_no_coverage_rather_than_zero_mastery():
    snapshots = [
        estimate([], uuid4(), STUDENT, COURSE, now=BASE_TIME) for _ in range(3)
    ]

    summary = course_summary(snapshots, COURSE)

    assert summary.evidence_coverage == 0.0
    assert summary.not_enough_evidence_count == 3
    assert summary.overall_confidence is Confidence.LOW
