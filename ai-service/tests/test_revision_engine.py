"""The things exam preparation must get right.

Two claims run through all of it, and both are easy to lose to a well-meaning
change.

**Readiness is not a predicted grade.** Nothing may output "you will pass" or
"you will score 78%". What it may say is what the evidence supports, how
confident that is, and what is missing - and where the evidence is too thin, it
must say so rather than produce a number.

**Phase 9 suggests; Phase 4 schedules.** There is one planning engine. A student
with two exams three days apart has one evening, and only the planner can divide
it. Every endpoint here returns signals and stops.
"""

from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import pytest

from app.mastery.schemas import MasteryState, SignalType
from app.revision import analysis, blueprint, priority
from app.revision import mock as mock_module
from app.revision.horizon import (
    allows_new_learning,
    horizon_for,
    is_actionable,
    urgency,
)
from app.revision.policy import get_policy
from app.revision.schemas import (
    MockMode,
    ReadinessReason,
    ReadinessState,
    RevisionStage,
    RiskFactor,
)
from app.revision.service import preparation_plan, readiness, revision_policy
from tests.mastery_fixtures import COURSE, STUDENT
from tests.revision_fixtures import (
    EXAM_TOPICS,
    NOW,
    TITLES,
    context,
    evaluation_for,
    full_coverage,
    half_assessed_course,
    hint_dependent_course,
    mixed_course,
    mock_question,
    mock_result,
    partial_coverage,
    recall_only_course,
    stale_course,
    thin_coverage,
    unassessed_topic,
    well_prepared_course,
)


def policy_for(**kwargs):
    ctx = context(**{k: v for k, v in kwargs.items() if k != "snapshots"})
    return revision_policy(ctx, kwargs.get("snapshots", mixed_course()), now=NOW)


def types_of(signals) -> set[SignalType]:
    return {s.signal_type for s in signals}


# --- Test 1: revision mode --------------------------------------------------------


def test_an_approaching_exam_prioritises_weakness_and_cumulative_retrieval():
    result = policy_for(days_to_exam=10, coverage=full_coverage())

    assert result.stage is RevisionStage.REVISION
    suggested = types_of(result.signals)
    assert SignalType.TARGETED_PRACTICE in suggested
    assert SignalType.MIXED_PRACTICE in suggested


def test_revision_never_produces_a_schedule():
    """There is one planning engine and it is Phase 4's.

    Asserted on the shape of every signal, because "signals only" is the kind of
    boundary that erodes one convenient field at a time.
    """
    result = policy_for(days_to_exam=10, coverage=full_coverage())

    for signal in result.signals:
        fields = set(signal.model_dump())
        assert "minutes" not in fields
        assert "scheduled_for" not in fields
        assert "day" not in fields
    assert not hasattr(result, "mission")


def test_final_preparation_starts_closer_to_the_exam_than_revision():
    far = policy_for(days_to_exam=18, coverage=full_coverage())
    near = policy_for(days_to_exam=2, coverage=full_coverage())

    assert far.stage is RevisionStage.REVISION
    assert near.stage is RevisionStage.FINAL_PREPARATION


def test_a_student_may_enter_revision_without_a_near_exam():
    """Revision is a choice as well as a consequence of the calendar."""
    result = policy_for(
        days_to_exam=60, coverage=full_coverage(), student_initiated=True
    )

    assert result.stage is RevisionStage.REVISION
    assert result.student_initiated is True


# --- Test 2 and 3: strong and stale topics ----------------------------------------


def test_a_strong_recent_topic_gets_less_work_rather_than_none():
    """Secure and Strong are statements about now, and both decay."""
    result = policy_for(days_to_exam=10, coverage=full_coverage(),
                        snapshots=well_prepared_course())
    suggested = types_of(result.signals)

    assert SignalType.LIGHT_REVIEW in suggested
    assert SignalType.TEACH_FOUNDATION not in suggested
    assert result.strong_topics


def test_a_strong_topic_gone_quiet_asks_for_retrieval_not_relearning():
    """The knowledge is probably intact and unexercised.

    Re-teaching it would waste the time of somebody who already knows it.
    """
    result = policy_for(days_to_exam=10, coverage=full_coverage(),
                        snapshots=stale_course())
    suggested = types_of(result.signals)

    assert SignalType.SCHEDULE_DELAYED_RETRIEVAL in suggested
    assert SignalType.TEACH_FOUNDATION not in suggested
    assert result.retrieval_targets


def test_staleness_is_recorded_per_topic():
    risks = priority.rank(stale_course(), horizon_for(on_date=None), NOW)

    assert all(RiskFactor.RETRIEVAL_OVERDUE in r.factors for r in risks)
    assert all(r.days_since_retrieval and r.days_since_retrieval > 30 for r in risks)


# --- Test 4: missing source coverage ----------------------------------------------


def test_a_topic_no_material_teaches_is_blocked_rather_than_practised():
    """Nothing can be practised into existence. The answer is more material."""
    result = policy_for(days_to_exam=10, coverage=partial_coverage())

    assert result.coverage_blocks
    suggested = types_of(result.signals)
    assert SignalType.SOURCE_COVERAGE_BLOCK in suggested


def test_a_blocked_topic_gets_no_practice_signal_of_its_own():
    """A block outranks everything else on that topic."""
    result = policy_for(days_to_exam=10, coverage=partial_coverage())
    blocked = set(result.coverage_blocks)

    for signal in result.signals:
        if signal.topic_uuid in blocked:
            assert signal.signal_type is SignalType.SOURCE_COVERAGE_BLOCK


def test_first_time_coverage_is_kept_apart_from_revision():
    """Teaching something for the first time is not revising it."""
    result = policy_for(days_to_exam=14, coverage=full_coverage())

    assert result.first_time_coverage
    assert set(result.first_time_coverage).isdisjoint(set(result.coverage_blocks))


def test_new_learning_is_discouraged_only_very_close_to_the_exam():
    """Revision mode does not mean never learn anything new."""
    far = horizon_for(on_date=(NOW + timedelta(days=14)).date(), now=NOW)
    near = horizon_for(on_date=(NOW + timedelta(days=1)).date(), now=NOW)

    assert allows_new_learning(far) is True
    assert allows_new_learning(near) is False


# --- Test 6, 7, 8: mock eligibility and scope -------------------------------------


def test_a_well_covered_course_produces_a_valid_mock_blueprint():
    built, eligibility = blueprint.build(
        COURSE, STUDENT, EXAM_TOPICS, full_coverage(), question_count=20
    )

    assert eligibility.eligible is True
    assert built is not None
    assert blueprint.validate(built) == []
    assert built.scope_coverage == 1.0


def test_a_course_with_almost_no_material_cannot_produce_a_mock():
    built, eligibility = blueprint.build(COURSE, STUDENT, EXAM_TOPICS, thin_coverage())

    assert eligibility.eligible is False
    assert eligibility.reason == "insufficient_source_coverage"
    assert built is None


def test_a_partly_covered_course_is_not_silently_reduced():
    """Proceeding by default would hand somebody a partial simulation."""
    built, eligibility = blueprint.build(
        COURSE, STUDENT, EXAM_TOPICS, partial_coverage()
    )

    assert eligibility.eligible is True
    assert eligibility.reduced_scope_available is True
    assert built is None


def test_a_reduced_scope_mock_states_the_share_it_covers():
    built, eligibility = blueprint.build(
        COURSE, STUDENT, EXAM_TOPICS, partial_coverage(), accept_reduced_scope=True
    )

    assert built is not None
    assert built.reduced_scope is True
    assert built.scope_coverage == 0.5
    assert any("50%" in w for w in built.warnings)
    assert len(built.uncovered_topic_uuids) == 2


# --- Test 9: question shortfall ---------------------------------------------------


def test_too_few_valid_questions_is_reported_rather_than_padded():
    """Inventing the missing twelve is the failure every phase exists to stop."""
    built, _ = blueprint.build(
        COURSE, STUDENT, EXAM_TOPICS, full_coverage(), question_count=40
    )

    short, reason = blueprint.shortfall(built, valid_question_count=18)

    assert short is True
    assert "18" in reason and "40" in reason


def test_a_nearly_full_blueprint_is_not_treated_as_a_shortfall():
    built, _ = blueprint.build(
        COURSE, STUDENT, EXAM_TOPICS, full_coverage(), question_count=20
    )

    short, _ = blueprint.shortfall(built, valid_question_count=18)

    assert short is False


# --- Test 29: mock topic balance --------------------------------------------------


def test_a_mock_covers_the_course_rather_than_the_weakest_topic():
    """A paper made of somebody's four worst areas simulates nothing."""
    built, _ = blueprint.build(
        COURSE, STUDENT, EXAM_TOPICS, full_coverage(), question_count=20
    )
    rules = get_policy().mock

    assert set(built.covered_topic_uuids) == set(EXAM_TOPICS)
    for share in built.topic_weights.values():
        assert share <= rules.maximum_topic_share + 0.05


def test_every_covered_topic_appears_at_least_once():
    """A mock that silently omits a topic looks complete and tests nothing."""
    built, _ = blueprint.build(
        COURSE, STUDENT, EXAM_TOPICS, full_coverage(), question_count=8
    )

    assert len(built.topic_weights) == len(EXAM_TOPICS)


def test_a_blueprint_that_does_not_add_up_is_rejected():
    built, _ = blueprint.build(
        COURSE, STUDENT, EXAM_TOPICS, full_coverage(), question_count=20
    )
    broken = built.model_copy(update={"marks_total": 0.0, "question_count": 3})

    problems = blueprint.validate(broken)

    assert problems
    assert any("marks" in p for p in problems)


# --- Test 10, 11, 12: modes -------------------------------------------------------


def started_mock(mode: MockMode = MockMode.TIMED, questions: int = 4):
    built, _ = blueprint.build(
        COURSE, STUDENT, EXAM_TOPICS, full_coverage(),
        question_count=questions, duration_minutes=60, mode=mode,
    )
    qs = [
        mock_question(EXAM_TOPICS[i % len(EXAM_TOPICS)], TITLES[i % len(TITLES)])
        for i in range(questions)
    ]
    return mock_module.start(built, qs, now=NOW) + (qs,)


def test_a_timed_mock_reveals_nothing_before_submission():
    mock, attempt, questions = started_mock(MockMode.TIMED)

    shown = mock_module.deliver(questions[0], attempt, mock)

    assert shown.expected_answer == ""
    assert shown.explanation == ""
    assert all(o.is_correct is False for o in shown.options)


def test_a_timed_mock_carries_a_stable_countdown():
    mock, _, _ = started_mock(MockMode.TIMED)

    assert mock.duration_seconds == 3600
    assert mock_module.remaining_seconds(mock, NOW) == 3600
    assert mock_module.remaining_seconds(mock, NOW + timedelta(minutes=10)) == 3000
    assert mock_module.deadline(mock) == NOW + timedelta(hours=1)


def test_an_untimed_mock_has_no_countdown_and_still_reveals_nothing():
    mock, attempt, questions = started_mock(MockMode.UNTIMED)

    assert mock.duration_seconds is None
    assert mock_module.remaining_seconds(mock, NOW) is None
    assert mock_module.is_expired(mock, NOW + timedelta(days=1)) is False
    assert mock_module.deliver(questions[0], attempt, mock).expected_answer == ""


def test_a_guided_mock_permits_hints_and_a_timed_one_does_not():
    guided, _, _ = started_mock(MockMode.GUIDED)
    timed, _, _ = started_mock(MockMode.TIMED)

    assert guided.hints_permitted is True
    assert timed.hints_permitted is False


def test_a_hint_claimed_in_a_mode_that_forbids_it_is_not_recorded():
    """The mode is the contract the evidence is weighed against.

    Letting a client set it would let a timed attempt claim a hint it could not
    have had, or a guided one claim independence it did not earn.
    """
    from app.assessments.schemas import AnswerSubmission

    mock, attempt, questions = started_mock(MockMode.TIMED)
    submission = AnswerSubmission(
        attempt_uuid=attempt.attempt_uuid,
        question_uuid=questions[0].uuid,
        text_answer="an answer",
        hint_used=True,
    )

    _, outcome = mock_module.submit_answer(mock, attempt, questions[0], submission)

    assert outcome.evaluation.hint_used is False


def test_guided_evidence_counts_for_less_than_timed_evidence():
    """Assisted practice must not look like exam performance."""
    factors = get_policy().mock.mode_evidence_factors

    assert factors[MockMode.GUIDED] < factors[MockMode.UNTIMED]
    assert factors[MockMode.UNTIMED] < factors[MockMode.TIMED]


# --- Test 13, 14: interruption and duplicate submission ---------------------------


def test_an_interrupted_mock_keeps_its_answers_and_its_order():
    from app.assessments.schemas import AnswerSubmission

    mock, attempt, questions = started_mock(MockMode.TIMED)
    attempt, _ = mock_module.submit_answer(
        mock, attempt, questions[0],
        AnswerSubmission(
            attempt_uuid=attempt.attempt_uuid,
            question_uuid=questions[0].uuid,
            text_answer="an answer",
        ),
    )
    before = list(attempt.questions)

    resumed, remaining, seconds = mock_module.resume(
        mock, attempt, now=NOW + timedelta(minutes=5)
    )

    assert attempt.questions == before
    assert questions[0].uuid not in remaining
    assert len(remaining) == 3
    assert seconds == 3300


def test_the_clock_keeps_running_through_an_interruption():
    """Pausing whenever a connection wobbles is both exploitable and impossible
    to reason about afterwards. The policy is stated up front."""
    mock, attempt, _ = started_mock(MockMode.TIMED)

    _, _, seconds = mock_module.resume(mock, attempt, now=NOW + timedelta(minutes=45))

    assert seconds == 900


def test_a_retried_submission_is_recognised_rather_than_counted_twice():
    from app.assessments.schemas import AnswerSubmission

    mock, attempt, questions = started_mock(MockMode.TIMED)
    submission = AnswerSubmission(
        attempt_uuid=attempt.attempt_uuid,
        question_uuid=questions[0].uuid,
        text_answer="an answer",
    )

    attempt, first = mock_module.submit_answer(mock, attempt, questions[0], submission)
    _, second = mock_module.submit_answer(mock, attempt, questions[0], submission)

    assert first.duplicate is False
    assert second.duplicate is True
    assert second.evidence_events == []


def test_finishing_a_mock_twice_keeps_the_first_submission_time():
    mock, _, _ = started_mock(MockMode.TIMED)

    once = mock_module.finish(mock, now=NOW + timedelta(minutes=30))
    twice = mock_module.finish(once, now=NOW + timedelta(minutes=50))

    assert twice.submitted_at == once.submitted_at


def test_an_expired_mock_is_reported_but_not_auto_submitted():
    """Laravel owns submission. This service saying a paper is over would be a
    second authority on the same fact."""
    mock, _, _ = started_mock(MockMode.TIMED)

    assert mock_module.is_expired(mock, NOW + timedelta(hours=2)) is True
    assert mock.submitted_at is None


# --- Test 15: a mock question is invalidated --------------------------------------


def finished_mock(correct_pattern: list[bool], mode: MockMode = MockMode.TIMED):
    mock, attempt, questions = started_mock(mode, questions=len(correct_pattern))
    evaluations = [
        evaluation_for(q, correct=c)
        for q, c in zip(questions, correct_pattern, strict=True)
    ]
    finished = mock_module.finish(mock, now=NOW + timedelta(minutes=30))
    return finished, questions, evaluations


def test_an_invalidated_question_is_excluded_from_the_mock_score():
    """The student is neither penalised nor credited for a broken item."""
    mock, questions, evaluations = finished_mock([True, True, False, True])

    full = analysis.analyse(mock, questions, evaluations, now=NOW)
    reduced = analysis.analyse(
        mock, questions, evaluations,
        invalidated_question_uuids=[questions[2].uuid], now=NOW,
    )

    assert full.valid_question_count == 4
    assert reduced.valid_question_count == 3
    assert reduced.max_score == 3.0
    assert reduced.invalidated_question_count == 1


def test_rescoring_keeps_the_original_result_intact():
    """A caller comparing before and after has both."""
    mock, questions, evaluations = finished_mock([True, True, True, True])
    original = analysis.analyse(mock, questions, evaluations, now=NOW)

    rescored = analysis.rescore(original, [questions[0].topic_uuid])

    assert original.max_score == 4.0
    assert rescored.max_score < original.max_score


# --- Test 16, 17, 18: what readiness is and is not --------------------------------


def test_a_course_with_no_evidence_says_so_rather_than_scoring_zero():
    """Fabricating a percentage here would be the most misleading thing this
    phase could produce."""
    empty = [
        unassessed_topic(uuid, title)
        for uuid, title in zip(EXAM_TOPICS, TITLES, strict=True)
    ]

    result = readiness(context(coverage=full_coverage()), empty, now=NOW)

    assert result.state is ReadinessState.NOT_ENOUGH_EVIDENCE
    assert result.internal_score is None
    assert result.display_score is None


def test_readiness_is_not_the_mock_score():
    """A good paper over half a course says nothing about the other half."""
    strong_mock = mock_result(share=0.8, scope_coverage=0.5)

    result = readiness(
        context(coverage=full_coverage()),
        half_assessed_course(),
        mocks=[strong_mock],
        now=NOW,
    )

    assert result.display_score != 80
    assert result.state is not ReadinessState.STRONG
    assert result.confidence.value != "high"


def test_strong_performance_on_half_a_course_limits_confidence():
    result = readiness(
        context(coverage=full_coverage()), half_assessed_course(), now=NOW
    )

    assert result.components.evidence_coverage == 0.5
    assert result.confidence.value == "low"
    assert ReadinessReason.TOPICS_NEVER_ASSESSED in result.limiting_reasons


def test_source_coverage_and_evidence_coverage_are_separate_components():
    """Material can teach a topic thoroughly while nobody has been asked."""
    result = readiness(
        context(coverage=full_coverage()), half_assessed_course(), now=NOW
    )

    assert result.components.source_coverage == 1.0
    assert result.components.evidence_coverage == 0.5


# --- Test 19: fuller evidence -----------------------------------------------------


def test_broad_recent_independent_evidence_with_a_mock_reaches_high_confidence():
    result = readiness(
        context(coverage=full_coverage()),
        well_prepared_course(),
        mocks=[mock_result(share=0.85, scope_coverage=1.0)],
        now=NOW,
    )

    assert result.state is ReadinessState.STRONG
    assert result.confidence.value == "high"
    assert ReadinessReason.MOCK_EVIDENCE_GOOD in result.supporting_reasons


def test_strong_requires_cumulative_practice():
    """A course tested only topic by topic has not been tested as a course."""
    gates = get_policy().gates

    assert gates.strong_requires_cumulative_practice is True

    result = readiness(context(coverage=full_coverage()), recall_only_course(), now=NOW)

    assert result.components.cumulative_practice == 0.0
    assert result.state is not ReadinessState.STRONG


# --- Test 20, 21, 22: the individual components -----------------------------------


def test_stale_evidence_lowers_confidence_without_erasing_what_was_learned():
    fresh = readiness(
        context(coverage=full_coverage()), well_prepared_course(), now=NOW
    )
    stale = readiness(context(coverage=full_coverage()), stale_course(), now=NOW)

    assert stale.components.recency < fresh.components.recency
    assert stale.confidence.rank < fresh.confidence.rank
    assert stale.state is not ReadinessState.NOT_ENOUGH_EVIDENCE


def test_hint_dependence_lowers_the_independence_component():
    """An exam has nobody available to hint."""
    independent = readiness(
        context(coverage=full_coverage()), well_prepared_course(), now=NOW
    )
    assisted = readiness(
        context(coverage=full_coverage()), hint_dependent_course(), now=NOW
    )

    assert assisted.components.independence < independent.components.independence
    assert ReadinessReason.HINT_DEPENDENT in assisted.limiting_reasons


def test_no_mixed_practice_limits_the_cumulative_component():
    """Ten questions on one topic are not cumulative practice."""
    result = readiness(context(coverage=full_coverage()), recall_only_course(), now=NOW)

    assert result.components.cumulative_practice == 0.0
    assert ReadinessReason.NO_CUMULATIVE_PRACTICE in result.limiting_reasons


def test_a_mock_counts_as_cumulative_practice():
    """It is mixed by construction."""
    without = readiness(
        context(coverage=full_coverage()), recall_only_course(), now=NOW
    )
    with_mock = readiness(
        context(coverage=full_coverage()), recall_only_course(),
        mocks=[mock_result()], now=NOW,
    )

    assert without.components.cumulative_practice == 0.0
    assert with_mock.components.cumulative_practice == 1.0


# --- Test 23: the course grows ----------------------------------------------------


def test_new_topics_entering_scope_lower_evidence_coverage():
    """The student did nothing. The course got bigger."""
    before = readiness(
        context(coverage=full_coverage(), topics=EXAM_TOPICS[:2]),
        well_prepared_course()[:2],
        now=NOW,
    )
    widened = EXAM_TOPICS[:2] + [uuid4(), uuid4()]
    after = readiness(
        context(coverage=dict.fromkeys(widened, "adequate"), topics=widened),
        well_prepared_course()[:2],
        now=NOW,
    )

    assert after.components.evidence_coverage < before.components.evidence_coverage
    assert after.state.rank <= before.state.rank


# --- Test 24, 25, 26: the date moves ----------------------------------------------


def test_an_exam_moving_closer_raises_the_emphasis():
    far = policy_for(days_to_exam=14, coverage=full_coverage())
    near = policy_for(days_to_exam=3, coverage=full_coverage())

    assert far.stage is RevisionStage.REVISION
    assert near.stage is RevisionStage.FINAL_PREPARATION
    assert SignalType.TIMED_PRACTICE in types_of(near.signals)
    assert SignalType.TIMED_PRACTICE not in types_of(far.signals)


def test_an_exam_moving_away_reduces_the_emergency():
    """Recomputed from the date, never remembered from the last run."""
    near = policy_for(days_to_exam=3, coverage=full_coverage())
    pushed_back = policy_for(days_to_exam=30, coverage=full_coverage())

    assert near.stage is RevisionStage.FINAL_PREPARATION
    assert pushed_back.stage is RevisionStage.NORMAL


def test_urgency_rises_as_the_exam_approaches_and_is_flat_without_a_date():
    far = horizon_for(on_date=(NOW + timedelta(days=30)).date(), now=NOW)
    near = horizon_for(on_date=(NOW + timedelta(days=2)).date(), now=NOW)
    undated = horizon_for(on_date=None, now=NOW)

    assert urgency(far) == 1.0
    assert urgency(near) > urgency(far)
    assert urgency(undated) == 1.0


def test_no_preparation_is_produced_for_an_exam_that_has_happened():
    result = policy_for(days_to_exam=-2, coverage=full_coverage())

    assert result.stage is RevisionStage.PAST
    assert result.signals == []
    assert is_actionable(result.horizon) is False


def test_an_archived_assessment_stops_producing_preparation():
    """The history stays; the urgency does not."""
    result = policy_for(days_to_exam=3, coverage=full_coverage(), archived=True)

    assert result.horizon.on_date is None
    assert result.horizon.days_remaining is None


def test_a_course_with_no_exam_date_can_still_be_revised():
    result = policy_for(days_to_exam=None, coverage=full_coverage(),
                        student_initiated=True)

    assert result.horizon.days_remaining is None
    assert result.stage is RevisionStage.REVISION
    assert result.signals


# --- Test 27, 28: several courses, and not enough time ----------------------------


def test_each_course_reports_its_own_risk_without_dividing_the_evening():
    """Two exams, one student, one evening. Phase 4 divides it."""
    database = policy_for(days_to_exam=2, coverage=full_coverage())
    networks = revision_policy(
        context(days_to_exam=3, coverage=full_coverage()),
        mixed_course(),
        now=NOW,
    )

    for result in (database, networks):
        assert result.course_uuid == COURSE
        assert not hasattr(result, "minutes")
        assert not hasattr(result, "mission")


def test_work_exceeding_the_time_available_is_reported_not_trimmed():
    """An exam tomorrow and five hours of work against ninety minutes is a real
    situation. The honest response is to say so."""
    result = policy_for(days_to_exam=1, coverage=full_coverage())

    plan = preparation_plan(result, available_minutes=60)

    assert plan.capacity_shortfall is True
    assert plan.estimated_minutes > 60
    assert "60" in plan.note


def test_enough_time_reports_no_shortfall():
    result = policy_for(days_to_exam=20, coverage=full_coverage(),
                        snapshots=well_prepared_course())

    plan = preparation_plan(result, available_minutes=600)

    assert plan.capacity_shortfall is False


# --- Test 31, 32: determinism and rebuild -----------------------------------------


def test_the_same_inputs_always_produce_the_same_readiness():
    """A disputed estimate that cannot be reproduced cannot be defended."""
    snapshots = mixed_course()
    ctx = context(coverage=partial_coverage())

    first = readiness(ctx, snapshots, now=NOW)
    second = readiness(ctx, snapshots, now=NOW)

    assert first.state is second.state
    assert first.internal_score == second.internal_score
    assert first.confidence is second.confidence
    assert first.evidence_snapshot_hash == second.evidence_snapshot_hash


def test_the_evidence_hash_changes_when_the_evidence_does():
    ctx = context(coverage=full_coverage())

    without = readiness(ctx, mixed_course(), now=NOW)
    with_mock = readiness(ctx, mixed_course(), mocks=[mock_result()], now=NOW)

    assert without.evidence_snapshot_hash != with_mock.evidence_snapshot_hash


def test_every_snapshot_records_the_rules_that_produced_it():
    result = readiness(context(coverage=full_coverage()), mixed_course(), now=NOW)

    assert result.readiness_policy_version
    assert result.component_weight_version
    assert result.confidence_policy_version


# --- Test 33 and the language guardrails ------------------------------------------


@pytest.mark.parametrize(
    "banned", ["grade", "predicted", "will_score", "forecast", "guarantee", "pass_"]
)
def test_a_readiness_snapshot_never_carries_a_prediction(banned):
    result = readiness(
        context(coverage=full_coverage()), well_prepared_course(), now=NOW
    )

    assert not any(banned in name for name in result.model_dump())


def test_readiness_has_its_own_vocabulary():
    """Readiness is about a course against a date; mastery is about one topic.

    The two share some words because the specification names them, so what is
    checked is that readiness carries states mastery does not, and that the
    enums are separate types no caller can confuse structurally.
    """
    readiness_values = {s.value for s in ReadinessState}
    mastery_values = {s.value for s in MasteryState}

    assert "limited" in readiness_values - mastery_values
    assert "moderate" in readiness_values - mastery_values
    assert "emerging" in mastery_values - readiness_values
    assert ReadinessState.STRONG is not MasteryState.STRONG


def test_a_mock_result_reports_its_scope_rather_than_implying_full_coverage():
    partial = mock_result(share=0.9, scope_coverage=0.6)

    assert partial.scope_coverage == 0.6
    assert partial.percentage == 90


def test_error_patterns_describe_answers_and_never_the_person():
    """"Careless" and "unmotivated" are guesses about somebody's mind that this
    product has no standing to make."""
    mock, questions, evaluations = finished_mock([True, False, True, False])

    result = analysis.analyse(mock, questions, evaluations, now=NOW)
    text = " ".join(p.description.lower() for p in result.error_patterns)

    for banned in ("careless", "lazy", "unmotivated", "anxious", "not trying",
                   "poor effort", "intelligence"):
        assert banned not in text


def test_an_inconsistent_topic_is_named_as_inconsistent_not_careless():
    pattern = [True, False, True, False, True, False]
    mock, questions, evaluations = finished_mock(pattern)

    result = analysis.analyse(mock, questions, evaluations, now=NOW)
    codes = {p.code for p in result.error_patterns}

    assert "careless" not in codes
    if "inconsistent_within_topic" in codes:
        pattern = next(
            p for p in result.error_patterns if p.code == "inconsistent_within_topic"
        )
        assert "inconsisten" in pattern.description.lower() or "correct in some" in (
            pattern.description.lower()
        )


# --- the readiness display --------------------------------------------------------


def test_the_displayed_number_never_contradicts_the_state():
    """"Developing, 89%" invites "then why am I not Moderate?"."""
    result = readiness(context(coverage=partial_coverage()), mixed_course(), now=NOW)
    thresholds = get_policy().thresholds

    assert result.display_score is not None
    if result.state is ReadinessState.MODERATE:
        assert result.display_score >= thresholds.moderate_enter * 100
        assert result.display_score < thresholds.strong_enter * 100


def test_readiness_reports_what_is_missing_rather_than_hiding_it():
    """One figure hides uncertainty; a list is what a student can act on."""
    blocked = readiness(context(coverage=partial_coverage()), mixed_course(), now=NOW)
    unassessed = readiness(context(coverage=full_coverage()), mixed_course(), now=NOW)

    assert "source_coverage" in {m.kind for m in blocked.missing_evidence}
    # A blocked topic reports the block, not the absent assessment: the answer
    # is material, and saying "not assessed" would point at the wrong fix.
    assert "never_assessed" in {m.kind for m in unassessed.missing_evidence}
    assert "no_mock" in {m.kind for m in blocked.missing_evidence}


def test_readiness_names_high_risk_topics():
    result = readiness(context(coverage=partial_coverage()), mixed_course(), now=NOW)

    assert result.high_risk_topics
    assert all(t.is_high_risk for t in result.high_risk_topics)
