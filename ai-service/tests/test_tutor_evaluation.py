"""Tutor evaluation harness.

Runs the whole evaluation set through a full session and measures the result.

The point of the harness is not that these particular numbers are good. It is
that the numbers exist and are computed the same way every time, so that when a
generation provider is wired in, the regression shows up as a number moving
rather than as a student noticing.

The two that must not move are `unsupported_claim_rate` and
`citation_failure_rate`. Both are zero today by construction, because nothing
in the extractive path writes a sentence a document did not contain. They are
asserted here so the day that stops being true is the day a test fails.
"""

from __future__ import annotations

import pytest

from app.evaluation.tutor import aggregate, hint_ladder_is_monotonic, measure_session
from app.tutor import session as tutor_session
from app.tutor.evidence import build_resolver_query, evidence_for
from app.tutor.schemas import HintLevel, StepType
from app.tutor.steps import generate_step_content
from tests.test_tutor_invariants import EVALUATION_SET
from tests.tutor_fixtures import (
    INNER_JOIN,
    INNER_JOIN_WITH_EXAMPLE,
    result,
    start_request,
    topic,
)


def run_session(title: str, sources, minutes: int = 20, concepts=None):
    """One full session over one fixture, with everything measured."""
    subject = topic(title=title, concepts=concepts or [])
    request = start_request(subject, minutes=minutes)
    evidence = evidence_for(build_resolver_query(title), list(sources))
    started = tutor_session.start_session(request, evidence)

    if started.is_blocked:
        metrics = measure_session(
            None,
            [],
            evidence,
            title,
            budget_minutes=minutes,
            blocked_reason=started.blocked.reason.value,
        )
        return subject, evidence, started, metrics

    contents = [
        generate_step_content(step, started.plan, subject, evidence)
        for step in started.plan.steps
    ]

    state = started.session_state
    events = []
    for _ in range(20):
        step = tutor_session._active_step(state)
        if step is None:
            break
        if step.interaction_required:
            outcome = tutor_session.submit_response(
                state, "it joins two tables", subject, evidence
            )
            events.extend(outcome.evidence_events)
            if outcome.branch.action.value != "continue":
                tutor_session.submit_response(
                    state,
                    started.plan.learning_objective,
                    subject,
                    evidence,
                )
        else:
            events.extend(
                tutor_session.advance_passive_step(
                    state, subject, evidence
                ).evidence_events
            )

    completion = tutor_session.complete_session(state, evidence, events)
    metrics = measure_session(
        started.plan,
        contents,
        evidence,
        title,
        events=events,
        completion=completion,
        budget_minutes=minutes,
    )
    return subject, evidence, started, metrics


@pytest.mark.parametrize(
    ("name", "title", "sources"),
    EVALUATION_SET,
    ids=[case[0] for case in EVALUATION_SET],
)
def test_no_fixture_produces_an_unsupported_claim(name, title, sources) -> None:
    """The grounding invariant, as the number that will move first."""
    _, _, _, metrics = run_session(title, sources)

    assert metrics.unsupported_claim_rate == 0.0, (
        f"{name} taught vocabulary its sources do not contain: "
        f"{metrics.unsupported_step_types}"
    )
    assert metrics.citation_failure_rate == 0.0, name


@pytest.mark.parametrize(
    ("name", "title", "sources"),
    EVALUATION_SET,
    ids=[case[0] for case in EVALUATION_SET],
)
def test_every_fixture_stays_concise_and_within_budget(name, title, sources) -> None:
    """Concision is measured, not trusted to the caps."""
    _, _, started, metrics = run_session(title, sources, minutes=20)
    if started.is_blocked:
        return

    assert metrics.average_step_words <= 120, name
    assert metrics.fits_budget, name
    assert metrics.interactions_offered >= 1, name


def test_the_thin_fixtures_block_rather_than_invent() -> None:
    """The sparse material must reach insufficient evidence, not a lesson."""
    thin = {"sparse slide", "outline only", "addition only", "low confidence ocr"}
    blocked = set()
    for name, title, sources in EVALUATION_SET:
        _, _, started, metrics = run_session(title, sources)
        if metrics.insufficient_evidence:
            blocked.add(name)
            assert started.blocked.reason.value
            assert metrics.steps_generated == 0

    assert thin <= blocked, f"these should have blocked: {thin - blocked}"


def test_the_rich_fixtures_teach_rather_than_refuse() -> None:
    """A gate that blocks everything is not a gate, it is a broken product."""
    teachable = {"sql joins", "left join", "normalization", "foreign keys"}
    taught = set()
    for name, title, sources in EVALUATION_SET:
        _, _, _, metrics = run_session(title, sources)
        if not metrics.insufficient_evidence:
            taught.add(name)
            assert metrics.steps_with_citations >= 1

    assert teachable <= taught, f"these should have taught: {teachable - taught}"


def test_the_conflicting_fixture_surfaces_its_disagreement() -> None:
    for name, title, sources in EVALUATION_SET:
        if name != "conflicting notes":
            continue
        _, _, _, metrics = run_session(title, sources)
        assert metrics.conflicts_surfaced >= 2
        return
    pytest.fail("the conflicting fixture is missing from the evaluation set")


def test_aggregating_the_set_reports_the_worst_case_not_just_the_mean() -> None:
    """A mean hides the one session that invented something."""
    runs = [run_session(title, sources)[3] for _, title, sources in EVALUATION_SET]
    summary = aggregate(runs)

    assert summary["sessions"] == len(EVALUATION_SET)
    assert summary["worst_unsupported_claim_rate"] == 0.0
    assert summary["worst_citation_failure_rate"] == 0.0
    assert summary["blocked_sessions"] >= 4
    assert summary["sessions_over_budget"] == 0
    assert summary["mean_steps_per_session"] > 0


def test_the_harness_reports_no_session_score() -> None:
    """A single number would be read as how well the student did."""
    _, _, _, metrics = run_session("INNER JOIN", [result(INNER_JOIN_WITH_EXAMPLE)])
    payload = metrics.as_dict()

    for key in payload:
        assert "mastery" not in key
        assert key != "score"
        assert "grade" not in key


def test_hint_ladders_are_checked_for_monotonicity() -> None:
    assert hint_ladder_is_monotonic(
        [HintLevel.DIRECTIONAL, HintLevel.STRONGER, HintLevel.WORKED_STEP]
    )
    assert not hint_ladder_is_monotonic([HintLevel.WORKED_STEP, HintLevel.DIRECTIONAL])


def test_a_real_ladder_only_ever_escalates() -> None:
    """Measured on a session rather than asserted about the policy."""
    subject = topic()
    evidence = evidence_for(build_resolver_query(subject.title), [result(INNER_JOIN)])
    started = tutor_session.start_session(
        start_request(subject, minutes=15), evidence
    )
    state = started.session_state

    levels: list[HintLevel] = []
    for _ in range(16):
        step = tutor_session._active_step(state)
        if step is None:
            break
        if step.step_type is StepType.ACTIVATE:
            tutor_session.submit_response(state, "primary keys", subject, evidence)
            continue
        if not step.interaction_required:
            tutor_session.advance_passive_step(state, subject, evidence)
            continue
        outcome = tutor_session.submit_response(
            state, "no idea at all", subject, evidence
        )
        if outcome.hint is not None:
            levels.append(outcome.hint.level)

    assert levels, "a wrong answer must earn a hint"
    assert hint_ladder_is_monotonic(levels)
