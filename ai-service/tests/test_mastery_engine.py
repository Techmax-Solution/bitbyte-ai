"""The eighteen things the mastery model must get right.

Each of these encodes a way the model could be wrong that nobody would notice
from the outside. A mastery estimate is not checkable by looking at it - a
student told they are Secure has no way to know whether that rested on twelve
varied unaided successes or on one lucky click - so the properties have to be
pinned here or they are not pinned anywhere.

The two that matter most, because they are the ones a well-meaning refactor
breaks:

**Not enough evidence is not zero.** A topic nobody has assessed has not been
failed. Showing 0% would be a claim about a student that no evidence supports,
and it is the single most damaging thing this model could display.

**Activity is not achievement.** Reading, scrolling, clicking Continue and
tapping through a deck are how learning happens and are not evidence that it
did. If any of them start moving the estimate, the product is measuring
compliance and calling it understanding.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.mastery.engine import estimate
from app.mastery.normalize import normalize_all
from app.mastery.policy import get_policy
from app.mastery.schemas import Confidence, MasteryState, MisconceptionStatus
from app.tutor.schemas import HintLevel
from tests.mastery_fixtures import (
    BASE_TIME,
    COURSE,
    STUDENT,
    TOPIC,
    flashcard_event,
    inner_join_only,
    lesson_event,
    normalised,
    passive_event,
    quiz_event,
    rapid_easy_success,
    strong_then_declining,
    sustained_mastery,
)


def mastery(evidence, **kwargs):
    """Estimate at the fixed base time, so ageing is reproducible."""
    kwargs.setdefault("now", BASE_TIME)
    return estimate(evidence, TOPIC, STUDENT, COURSE, **kwargs)


# --- Test 1: no evidence ----------------------------------------------------------


def test_a_topic_with_no_evidence_says_so_rather_than_scoring_zero():
    """The most damaging thing this model could display.

    A new topic has not been failed. It has not been asked about.
    """
    snapshot = mastery([])

    assert snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE
    assert snapshot.internal_score is None
    assert snapshot.display_score is None


def test_no_evidence_is_never_rendered_as_a_percentage():
    snapshot = mastery([])

    assert snapshot.display_score is None
    assert snapshot.display_score != 0


def test_no_evidence_reports_why_rather_than_reporting_weakness():
    from app.mastery.schemas import ReasonCode

    snapshot = mastery([])

    assert ReasonCode.NOT_ENOUGH_EVIDENCE in snapshot.reason_codes
    assert snapshot.confidence is Confidence.LOW


# --- Test 2: passive activity -----------------------------------------------------


def test_reading_a_lesson_produces_no_mastery_at_all():
    """Activity is not achievement.

    If this ever passes evidence through, the product is measuring compliance.
    """
    snapshot = mastery(normalised(*[passive_event(days_ago=d) for d in range(6)]))

    assert snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE
    assert snapshot.evidence_summary.total_events == 0


def test_passive_events_are_dropped_before_they_reach_the_calculation():
    """Dropped, not scored zero. A step that was read is not a wrong answer."""
    evidence = normalize_all([passive_event(), passive_event(days_ago=1)])

    assert evidence == []


def test_passive_activity_cannot_dilute_real_evidence():
    """Reading pages must not move an estimate in either direction."""
    real = [quiz_event(correct=True, days_ago=d) for d in (5, 3, 1)]

    without = mastery(normalised(*real))
    with_passive = mastery(normalised(*real, passive_event(), passive_event()))

    assert without.state is with_passive.state
    assert without.internal_score == with_passive.internal_score


# --- Test 3: one easy flashcard ---------------------------------------------------


def test_one_card_rated_easy_is_not_mastery():
    """The whole of Phase 6's rule, as arithmetic.

    One Easy means one card felt easy once.
    """
    snapshot = mastery(normalised(flashcard_event(rating="easy")))

    assert snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE
    assert snapshot.state is not MasteryState.SECURE
    assert snapshot.state is not MasteryState.STRONG


def test_a_handful_of_easy_cards_still_cannot_reach_secure():
    snapshot = mastery(
        normalised(*[flashcard_event(rating="easy", days_ago=0) for _ in range(6)])
    )

    assert snapshot.state not in {MasteryState.SECURE, MasteryState.STRONG}


def test_flashcards_carry_less_weight_than_quiz_answers():
    """Same verdict, different activity, different evidential value."""
    cards = mastery(
        normalised(*[flashcard_event(rating="good", days_ago=d) for d in (3, 2, 1)])
    )
    quizzes = mastery(
        normalised(*[quiz_event(correct=True, days_ago=d) for d in (3, 2, 1)])
    )

    assert (
        cards.evidence_summary.effective_weight
        < quizzes.evidence_summary.effective_weight
    )


# --- Test 4: same-session repetition ----------------------------------------------


def test_relearning_in_one_sitting_is_worth_less_than_remembering_later():
    """Again then Good five minutes later is relearning.

    Counting it as retention is how a deck-tapping session starts to look like
    durable knowledge.
    """
    same_session = mastery(
        normalised(
            flashcard_event(rating="again", days_ago=1),
            flashcard_event(
                rating="good", days_ago=1, same_session=True, elapsed_hours=0.1
            ),
        )
    )
    delayed = mastery(
        normalised(
            flashcard_event(rating="again", days_ago=8),
            flashcard_event(rating="good", days_ago=1, elapsed_hours=168.0),
        )
    )

    assert (
        same_session.evidence_summary.effective_weight
        < delayed.evidence_summary.effective_weight
    )
    assert delayed.evidence_summary.delayed_retrieval_events == 1
    assert same_session.evidence_summary.delayed_retrieval_events == 0


def test_same_session_repetition_still_counts_for_something():
    """Relearning is learning. It is just not retention evidence."""
    snapshot = mastery(
        normalised(
            flashcard_event(rating="good", days_ago=1, same_session=True),
        )
    )

    assert snapshot.evidence_summary.same_session_events == 1


def test_evidence_from_one_sitting_cannot_reach_secure():
    snapshot = mastery(rapid_easy_success(count=12))

    assert snapshot.evidence_summary.distinct_days == 1
    assert snapshot.state not in {MasteryState.SECURE, MasteryState.STRONG}


# --- Test 5: delayed retrieval ----------------------------------------------------


def test_recalling_material_days_later_is_stronger_evidence():
    from app.mastery.schemas import ReasonCode

    snapshot = mastery(
        normalised(
            quiz_event(correct=True, days_ago=10),
            flashcard_event(rating="good", days_ago=3, elapsed_hours=168.0),
            quiz_event(correct=True, days_ago=1),
        )
    )

    assert snapshot.evidence_summary.delayed_retrieval_events == 1
    assert ReasonCode.DELAYED_RETRIEVAL_SUCCESS in snapshot.reason_codes


def test_a_delayed_success_outweighs_an_immediate_one():
    immediate = mastery(
        normalised(flashcard_event(rating="good", days_ago=1, elapsed_hours=0.5))
    )
    delayed = mastery(
        normalised(flashcard_event(rating="good", days_ago=1, elapsed_hours=200.0))
    )

    assert (
        delayed.evidence_summary.effective_weight
        > immediate.evidence_summary.effective_weight
    )


# --- Test 6: easy recall only -----------------------------------------------------


def test_many_easy_questions_improve_mastery_without_reaching_the_top():
    """Scenario A. The score is excellent; the evidence is narrow.

    Nothing in one sitting of recognition questions shows the knowledge
    survived the afternoon.
    """
    snapshot = mastery(rapid_easy_success(count=10))

    assert snapshot.state is MasteryState.DEVELOPING
    assert snapshot.state is not MasteryState.STRONG
    assert snapshot.confidence is not Confidence.HIGH


def test_narrow_evidence_is_named_as_the_limit():
    from app.mastery.schemas import ReasonCode

    snapshot = mastery(rapid_easy_success(count=10))

    assert ReasonCode.LOW_EVIDENCE_VARIETY in snapshot.reason_codes
    assert ReasonCode.SAME_SESSION_ONLY in snapshot.reason_codes


def test_the_displayed_number_never_contradicts_the_state():
    """"Developing, 100%" invites "then why am I not Secure?"

    The honest answer - that the evidence is narrow rather than the answers
    wrong - is not what 100% conveys.
    """
    snapshot = mastery(rapid_easy_success(count=10))
    policy = get_policy()

    assert snapshot.display_score is not None
    assert snapshot.display_score < policy.thresholds.secure_enter * 100


# --- Test 7: application success --------------------------------------------------


def test_applying_knowledge_counts_for_more_than_recognising_it():
    recall = mastery(
        normalised(
            *[
                quiz_event(correct=True, days_ago=d, skill_type="recall")
                for d in (5, 3, 1)
            ]
        )
    )
    application = mastery(
        normalised(
            *[
                quiz_event(correct=True, days_ago=d, skill_type="application")
                for d in (5, 3, 1)
            ]
        )
    )

    assert (
        application.evidence_summary.effective_weight
        > recall.evidence_summary.effective_weight
    )


def test_application_evidence_is_recorded_and_reported():
    from app.mastery.schemas import ReasonCode

    snapshot = mastery(
        normalised(
            quiz_event(correct=True, days_ago=3),
            quiz_event(correct=True, days_ago=1, skill_type="application"),
        )
    )

    assert snapshot.evidence_summary.application_events == 1
    assert ReasonCode.APPLICATION_SUCCESS in snapshot.reason_codes


def test_no_application_evidence_blocks_the_top_state():
    """Strong is a claim about transfer, not about a run of correct answers."""
    from app.mastery.schemas import ReasonCode

    snapshot = mastery(
        normalised(
            *[
                quiz_event(correct=True, days_ago=d, skill_type="recall")
                for d in (20, 16, 12, 8, 5, 2)
            ],
            flashcard_event(rating="good", days_ago=6, elapsed_hours=200.0),
        )
    )

    assert snapshot.state is not MasteryState.STRONG
    assert ReasonCode.NO_APPLICATION_EVIDENCE in snapshot.reason_codes


# --- Test 8: hinted success -------------------------------------------------------


def test_correct_after_hints_is_positive_but_weaker():
    """Do not discard hinted success. Do not treat it as equal."""
    unaided = mastery(normalised(quiz_event(correct=True, days_ago=1)))
    hinted = mastery(
        normalised(
            quiz_event(correct=True, days_ago=1, hint=HintLevel.STRONGER)
        )
    )

    assert hinted.evidence_summary.effective_weight > 0
    assert (
        hinted.evidence_summary.effective_weight
        < unaided.evidence_summary.effective_weight
    )


def test_mostly_hinted_success_cannot_reach_secure():
    """90% reached after hints is not the same demonstration as 90% unaided."""
    from app.mastery.schemas import ReasonCode

    snapshot = mastery(
        normalised(
            *[
                lesson_event(correct=True, days_ago=d, hint=HintLevel.STRONGER)
                for d in (9, 7, 5, 3, 1)
            ],
            quiz_event(correct=True, days_ago=8),
        )
    )

    assert snapshot.state not in {MasteryState.SECURE, MasteryState.STRONG}
    assert ReasonCode.HINT_DEPENDENT_SUCCESS in snapshot.reason_codes


def test_reaching_the_answer_on_a_later_attempt_is_weaker_than_first_time():
    first_time = mastery(normalised(quiz_event(correct=True, days_ago=1)))
    third_time = mastery(
        normalised(quiz_event(correct=True, days_ago=1, attempts=3))
    )

    assert (
        third_time.evidence_summary.effective_weight
        < first_time.evidence_summary.effective_weight
    )
    assert third_time.evidence_summary.effective_weight > 0


def test_a_hinted_success_is_counted_separately_from_an_independent_one():
    snapshot = mastery(
        normalised(
            quiz_event(correct=True, days_ago=2),
            quiz_event(correct=True, days_ago=1, hint=HintLevel.DIRECTIONAL),
        )
    )

    assert snapshot.evidence_summary.independent_successes == 1
    assert snapshot.evidence_summary.hinted_successes == 1


# --- Test 9: one failure after a strong history -----------------------------------


def test_one_wrong_answer_does_not_collapse_months_of_evidence():
    """A bad moment is not a reassessment."""
    history = [
        quiz_event(correct=True, days_ago=d, skill_type="application")
        for d in (30, 25, 20, 15, 10)
    ]

    before = mastery(normalised(*history))
    after = mastery(
        normalised(*history, quiz_event(correct=False, days_ago=1)),
        previous_state=before.state,
    )

    assert after.state is not MasteryState.EMERGING
    assert after.internal_score > 0.5


def test_hysteresis_keeps_a_state_that_was_earned():
    """Entering a state takes more than keeping one.

    Without the gap a student near a boundary flickers between two states with
    every answer, which reads as the system being arbitrary.
    """
    policy = get_policy()

    assert policy.thresholds.secure_stay < policy.thresholds.secure_enter
    assert policy.thresholds.strong_stay < policy.thresholds.strong_enter
    assert policy.thresholds.developing_stay < policy.thresholds.developing_enter


# --- Test 10: repeated recent failure ---------------------------------------------


def test_several_recent_failures_move_the_estimate_down():
    from app.mastery.schemas import ReasonCode

    snapshot = mastery(
        strong_then_declining(), previous_state=MasteryState.STRONG
    )

    assert snapshot.state in {MasteryState.DEVELOPING, MasteryState.EMERGING}
    assert ReasonCode.REPEATED_RECENT_FAILURE in snapshot.reason_codes


def test_a_decline_is_gradual_rather_than_a_collapse():
    """Strong to Developing, not Strong to Emerging.

    The history is still there and still means something.
    """
    snapshot = mastery(
        strong_then_declining(), previous_state=MasteryState.STRONG
    )

    assert snapshot.state is not MasteryState.NOT_ENOUGH_EVIDENCE
    assert snapshot.internal_score > 0.0


def test_a_student_answering_everything_wrong_is_emerging_not_unassessed():
    """Low is a finding. "Not enough evidence" means nobody asked.

    Reporting a struggling student as unassessed would hide the clearest signal
    the system has that they need help.
    """
    snapshot = mastery(
        normalised(*[quiz_event(correct=False, days_ago=d) for d in (5, 4, 3, 2, 1)])
    )

    assert snapshot.state is MasteryState.EMERGING
    assert snapshot.state is not MasteryState.NOT_ENOUGH_EVIDENCE
    assert snapshot.internal_score == 0.0


# --- Test 11: partial credit ------------------------------------------------------


def test_a_partially_correct_answer_contributes_partial_evidence():
    """0.6 on a rubric is not a zero, and it is not a one."""
    partial = mastery(
        normalised(
            *[
                quiz_event(days_ago=d, score=0.6, max_score=1.0)
                for d in (5, 3, 1)
            ]
        )
    )
    wrong = mastery(
        normalised(*[quiz_event(correct=False, days_ago=d) for d in (5, 3, 1)])
    )
    right = mastery(
        normalised(*[quiz_event(correct=True, days_ago=d) for d in (5, 3, 1)])
    )

    assert wrong.internal_score < partial.internal_score < right.internal_score


def test_partial_credit_is_proportional_to_the_score():
    low = mastery(
        normalised(
            *[quiz_event(days_ago=d, score=0.3, max_score=1.0) for d in (3, 2, 1)]
        )
    )
    high = mastery(
        normalised(
            *[quiz_event(days_ago=d, score=0.9, max_score=1.0) for d in (3, 2, 1)]
        )
    )

    assert low.internal_score < high.internal_score


# --- Tests 12 and 13: invalid and disputed evidence -------------------------------


def test_invalid_evidence_contributes_nothing():
    """A question confirmed broken stops counting entirely."""
    valid_only = mastery(
        normalised(*[quiz_event(correct=True, days_ago=d) for d in (3, 2, 1)])
    )
    with_invalid = mastery(
        normalised(
            *[quiz_event(correct=True, days_ago=d) for d in (3, 2, 1)],
            quiz_event(correct=False, days_ago=1, validity="invalid"),
        )
    )

    assert with_invalid.internal_score == valid_only.internal_score
    assert with_invalid.evidence_summary.invalid_events == 1


def test_invalid_evidence_is_recorded_rather_than_discarded():
    """Preserved for audit. A student must be able to see what was excluded."""
    snapshot = mastery(
        normalised(
            quiz_event(correct=True, days_ago=2),
            quiz_event(correct=True, days_ago=1, validity="invalid"),
        )
    )

    assert snapshot.evidence_summary.invalid_events == 1
    excluded = [c for c in snapshot.contributions if c.excluded]
    assert excluded
    assert excluded[0].exclusion_reason


def test_disputed_evidence_counts_for_less_without_being_thrown_away():
    """Most reports are not upheld.

    Dropping disputed evidence outright would let any student delete
    inconvenient evidence by reporting the question.
    """
    policy = get_policy()

    assert 0 < policy.weights.disputed_factor < policy.weights.valid_factor

    snapshot = mastery(
        normalised(
            quiz_event(correct=True, days_ago=2),
            quiz_event(correct=False, days_ago=1, validity="disputed"),
        )
    )

    assert snapshot.evidence_summary.disputed_events == 1
    assert snapshot.evidence_summary.effective_weight > 0


def test_disputed_evidence_caps_confidence():
    """Part of what the estimate rests on is itself in question."""
    snapshot = mastery(
        normalised(
            *[quiz_event(correct=True, days_ago=d) for d in (20, 15, 10, 5, 2)],
            quiz_event(correct=True, days_ago=1, validity="disputed"),
        )
    )

    assert snapshot.confidence is not Confidence.HIGH


def test_supplementary_work_is_not_evidence_about_the_course():
    """Real learning, about something other than the confirmed course."""
    snapshot = mastery(
        normalised(
            *[
                quiz_event(correct=True, days_ago=d, validity="provisional")
                for d in (3, 2, 1)
            ]
        )
    )

    assert snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE


# --- Test 14: a question is invalidated later -------------------------------------


def test_invalidating_a_question_changes_the_estimate_it_supported():
    """Mastery must be recomputable when its basis is withdrawn.

    Leaving a stale estimate standing on evidence nobody stands behind is the
    failure this whole mechanism exists to prevent.
    """
    shared = uuid4()
    history = [quiz_event(correct=True, days_ago=d) for d in (6, 4)]
    disputed_question = quiz_event(correct=True, days_ago=2, uuid=shared)

    before = mastery(normalised(*history, disputed_question))
    after = mastery(
        normalised(
            *history,
            quiz_event(correct=True, days_ago=2, uuid=shared, validity="invalid"),
        )
    )

    assert before.evidence_summary.valid_events == 3
    assert after.evidence_summary.valid_events == 2
    assert after.evidence_snapshot_hash != before.evidence_snapshot_hash


def test_the_evidence_hash_distinguishes_a_changed_basis():
    """Tells "the model changed" from "the evidence changed"."""
    shared = uuid4()
    valid = mastery(normalised(quiz_event(correct=True, uuid=shared)))
    invalid = mastery(
        normalised(quiz_event(correct=True, uuid=shared, validity="invalid"))
    )

    assert valid.evidence_snapshot_hash != invalid.evidence_snapshot_hash


# --- Test 15: duplicate delivery --------------------------------------------------


def test_the_same_event_delivered_twice_is_counted_once():
    """A retried submission must not inflate the evidence a student is judged
    on. Counting it twice would be completely invisible."""
    shared = uuid4()
    event = quiz_event(correct=True, days_ago=1, uuid=shared)

    once = normalize_all([event])
    twice = normalize_all([event, event])

    assert len(once) == len(twice) == 1


def test_previously_applied_events_are_not_folded_in_again():
    """The guard an incremental update relies on."""
    shared = uuid4()
    event = quiz_event(correct=True, uuid=shared)

    assert normalize_all([event], already_applied=[shared]) == []


def test_a_duplicated_quiz_submission_does_not_change_the_estimate():
    events = [quiz_event(correct=True, days_ago=d) for d in (5, 3, 1)]

    clean = mastery(normalize_all(events))
    doubled = mastery(normalize_all([*events, *events]))

    assert clean.internal_score == doubled.internal_score
    assert clean.state is doubled.state


# --- Test 16: out-of-order arrival ------------------------------------------------


def test_events_arriving_out_of_order_produce_the_same_estimate():
    """Queues retry and phones reconnect.

    A model that trusted arrival order would give two students with identical
    histories different estimates.
    """
    events = [
        quiz_event(correct=True, days_ago=10),
        quiz_event(correct=False, days_ago=5),
        quiz_event(correct=True, days_ago=1),
    ]

    in_order = mastery(normalize_all(events))
    reversed_order = mastery(normalize_all(list(reversed(events))))

    assert in_order.internal_score == reversed_order.internal_score
    assert in_order.state is reversed_order.state


def test_normalisation_sorts_evidence_by_when_it_happened():
    events = [
        quiz_event(correct=True, days_ago=1),
        quiz_event(correct=True, days_ago=9),
        quiz_event(correct=True, days_ago=5),
    ]

    evidence = normalize_all(events)
    moments = [item.occurred_at for item in evidence]

    assert moments == sorted(moments)


# --- Test 17: subskill coverage ---------------------------------------------------


def test_extensive_evidence_on_one_subskill_cannot_carry_a_whole_topic():
    """Twelve INNER JOIN answers demonstrate a great deal about INNER JOIN and
    nothing about LEFT JOIN."""
    from app.mastery.schemas import ReasonCode

    snapshot = mastery(
        inner_join_only(),
        expected_subskills=["INNER JOIN", "LEFT JOIN", "RIGHT JOIN"],
    )

    assert snapshot.state is not MasteryState.STRONG
    assert ReasonCode.SUBSKILL_COVERAGE_INCOMPLETE in snapshot.reason_codes
    assert "LEFT JOIN" in snapshot.uncovered_subskills
    assert "RIGHT JOIN" in snapshot.uncovered_subskills


def test_an_unevidenced_subskill_is_reported_rather_than_omitted():
    """The gap is the finding."""
    snapshot = mastery(
        inner_join_only(), expected_subskills=["INNER JOIN", "LEFT JOIN"]
    )
    by_name = {item.name: item for item in snapshot.subskills}

    assert by_name["LEFT JOIN"].state is MasteryState.NOT_ENOUGH_EVIDENCE
    assert by_name["LEFT JOIN"].evidence_count == 0
    assert by_name["INNER JOIN"].evidence_count > 0


def test_subskills_are_not_averaged_into_a_topic_score():
    """100% on one part and nothing on two others is not 33%.

    It is a well-evidenced corner of an otherwise unassessed topic, and the two
    call for different responses.
    """
    snapshot = mastery(
        inner_join_only(), expected_subskills=["INNER JOIN", "LEFT JOIN", "RIGHT JOIN"]
    )

    assert snapshot.internal_score > 0.5
    assert snapshot.state is MasteryState.DEVELOPING


def test_a_topic_with_no_declared_subskills_is_not_penalised_for_structure():
    """Inventing structure the course does not have would manufacture gaps
    nobody can close."""
    flat = mastery(inner_join_only())
    structured = mastery(
        inner_join_only(), expected_subskills=["INNER JOIN", "LEFT JOIN", "RIGHT JOIN"]
    )

    assert flat.uncovered_subskills == []
    assert flat.state is MasteryState.SECURE
    assert structured.state is MasteryState.DEVELOPING


# --- Test 18: scope expansion -----------------------------------------------------


def test_new_material_widening_a_topic_reduces_confidence():
    """The student did nothing and their understanding did not change.

    The topic changed. Saying so through confidence is the honest way to put
    it: what is known is still known, and there is now more that is not.
    """
    from app.mastery.schemas import ReasonCode

    before = mastery(sustained_mastery(), expected_subskills=["INNER JOIN"])
    after = mastery(
        sustained_mastery(),
        expected_subskills=["INNER JOIN", "LEFT JOIN", "RIGHT JOIN"],
        previously_expected_subskills=["INNER JOIN"],
    )

    assert ReasonCode.SCOPE_EXPANDED in after.reason_codes
    assert after.confidence.rank <= before.confidence.rank


def test_a_widened_topic_does_not_stay_strong_on_the_old_evidence():
    """Mastery of newly added content cannot be assumed."""
    after = mastery(
        sustained_mastery(),
        expected_subskills=["INNER JOIN", "LEFT JOIN", "RIGHT JOIN"],
        previously_expected_subskills=["INNER JOIN"],
    )

    assert after.state is not MasteryState.STRONG


def test_source_coverage_and_mastery_coverage_are_different_questions():
    """A topic can be thoroughly taught and entirely unassessed.

    Phase 3 answers whether the material explains it. This answers whether the
    student has shown they understand it. Merging them sends a student to
    revise something their materials never taught, or marks them down for not
    having been asked.
    """
    snapshot = mastery([])

    assert snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE
    fields = set(snapshot.model_dump())
    assert "source_coverage_status" not in fields
    assert "coverage_status" not in fields


# --- recomputability --------------------------------------------------------------


def test_the_same_evidence_always_produces_the_same_estimate():
    """Mandatory. A disputed estimate that cannot be reproduced cannot be
    defended."""
    evidence = sustained_mastery()

    first = mastery(evidence)
    second = mastery(evidence)

    assert first.state is second.state
    assert first.internal_score == second.internal_score
    assert first.confidence is second.confidence
    assert first.evidence_snapshot_hash == second.evidence_snapshot_hash


def test_every_snapshot_records_the_rules_that_produced_it():
    """"Why was I Secure in March" has to be answerable against March's rules."""
    snapshot = mastery(sustained_mastery())

    assert snapshot.mastery_policy_version
    assert snapshot.weight_config_version
    assert snapshot.recency_policy_version
    assert snapshot.confidence_policy_version


def test_every_counted_event_is_traceable_to_its_contribution():
    """Auditability: which evidence produced this, and what was each worth."""
    evidence = sustained_mastery()
    snapshot = mastery(evidence)

    assert len(snapshot.contributions) == len(evidence)
    for contribution in snapshot.contributions:
        assert contribution.source_event_uuid
        if not contribution.excluded:
            assert contribution.weight > 0


# --- misconceptions ---------------------------------------------------------------


def test_a_repeated_confusion_is_marked_as_a_pattern():
    from tests.mastery_fixtures import repeated_misconception

    snapshot = mastery(repeated_misconception())
    records = {record.code: record for record in snapshot.misconceptions}

    assert records["confuses_left_and_inner_join"].status is (
        MisconceptionStatus.REPEATED
    )


def test_a_confusion_can_be_resolved_by_demonstrated_success():
    """Every misconception must be able to reach resolved.

    A system that could only accumulate them would be building a permanent
    record of somebody's worst moments.
    """
    from tests.mastery_fixtures import resolved_misconception

    snapshot = mastery(resolved_misconception())
    records = {record.code: record for record in snapshot.misconceptions}

    assert records["confuses_left_and_inner_join"].status is (
        MisconceptionStatus.RESOLVED
    )
    assert not snapshot.unresolved_misconceptions


def test_resolving_a_confusion_keeps_its_history():
    from tests.mastery_fixtures import resolved_misconception

    snapshot = mastery(resolved_misconception())
    record = snapshot.misconceptions[0]

    assert record.observation_count == 2
    assert record.first_observed_at is not None


def test_unresolved_confusion_reduces_the_estimate_but_not_without_limit():
    """A student with several open confusions on a topic they are actively
    learning is normal. An uncapped penalty would drive the estimate to zero
    exactly when they are doing the work."""
    policy = get_policy()

    assert policy.misconceptions.maximum_penalty <= 0.25


def test_a_misconception_from_an_invalid_question_is_not_held_against_anyone():
    """A confusion inferred from a broken question is an accusation the
    evidence does not support."""
    snapshot = mastery(
        normalised(
            quiz_event(correct=True, days_ago=3),
            quiz_event(
                correct=False,
                days_ago=1,
                validity="invalid",
                misconceptions=["confuses_joins"],
            ),
        )
    )

    assert snapshot.misconceptions == []


# --- recency ----------------------------------------------------------------------


def test_older_evidence_counts_for_less_than_recent_evidence():
    recent = mastery(normalised(quiz_event(correct=True, days_ago=1)))
    old = mastery(normalised(quiz_event(correct=True, days_ago=120)))

    assert (
        old.evidence_summary.effective_weight
        < recent.evidence_summary.effective_weight
    )


def test_old_evidence_is_never_erased_entirely():
    """Knowledge does not vanish because nobody asked about it."""
    policy = get_policy()
    very_old = mastery(normalised(quiz_event(correct=True, days_ago=3650)))

    assert policy.recency.minimum_recency_factor > 0
    assert very_old.evidence_summary.effective_weight > 0


def test_ageing_shows_up_as_reduced_confidence_rather_than_a_lower_estimate():
    from app.mastery.schemas import ReasonCode

    stale = mastery(
        normalised(
            *[
                quiz_event(correct=True, days_ago=d, skill_type="application")
                for d in (200, 195, 190, 185, 180)
            ]
        )
    )

    assert ReasonCode.EVIDENCE_AGED in stale.reason_codes
    assert stale.confidence is not Confidence.HIGH
    assert stale.internal_score > 0.5


# --- source and question quality --------------------------------------------------


def test_evidence_from_badly_read_material_counts_for_less():
    """Source quality affects how much an observation tells you.

    It does not affect whether the student was right, and confusing the two
    would mark somebody down for their lecturer's photocopier.
    """
    clean = mastery(normalised(quiz_event(correct=True, source_quality="high")))
    scanned = mastery(normalised(quiz_event(correct=True, source_quality="low")))

    assert (
        scanned.evidence_summary.effective_weight
        < clean.evidence_summary.effective_weight
    )


def test_evidence_from_an_unusable_source_counts_for_nothing():
    snapshot = mastery(
        normalised(
            *[
                quiz_event(correct=True, days_ago=d, source_quality="unusable")
                for d in (3, 2, 1)
            ]
        )
    )

    assert snapshot.state is MasteryState.NOT_ENOUGH_EVIDENCE


def test_a_question_the_gate_was_unsure_about_counts_for_less():
    """Phase 7's quality confidence flows through to the evidence."""
    trusted = mastery(normalised(quiz_event(correct=True, quality="high")))
    shaky = mastery(normalised(quiz_event(correct=True, quality="low")))

    assert (
        shaky.evidence_summary.effective_weight
        < trusted.evidence_summary.effective_weight
    )


# --- what a snapshot may never say ------------------------------------------------


@pytest.mark.parametrize(
    "banned", ["grade", "iq", "intelligence", "ability", "predicted", "percentile"]
)
def test_a_snapshot_never_carries_a_judgement_about_the_person(banned):
    """Mastery is an estimate of topic understanding.

    It is not a grade, not a predicted exam score, and not a statement about
    what someone is capable of.
    """
    snapshot = mastery(sustained_mastery())

    assert not any(banned in name for name in snapshot.model_dump())
