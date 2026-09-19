"""Flashcard invariants.

Properties that must hold for every card and every review, not just the ones
somebody thought to write a case for.

These are the tests worth keeping when the implementation is rewritten. An
acceptance test says "this input produces that output"; an invariant says
"nothing this system does may ever produce that output", which is the claim the
product actually makes to a student.

Each is checked across the whole evaluation set rather than one happy path,
because the failures they guard against appear on the source nobody tried.
"""

from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import pytest

from app.flashcards.generation import create_personal_card, generate_for_topic
from app.flashcards.lifecycle import record_student_edit, revalidate
from app.flashcards.policy import get_policy
from app.flashcards.queue import build_queue
from app.flashcards.review import submit_review
from app.flashcards.scheduler import get_scheduler
from app.flashcards.schemas import (
    CardOrigin,
    CardStatus,
    GenerationStatus,
    PersonalCardRequest,
    RevalidationOutcome,
    RevalidationRequest,
    ReviewQueueRequest,
    ReviewRating,
    ReviewSubmission,
)
from app.tutor.concepts import stems
from app.tutor.schemas import ContentProvenance, EvidenceStrength
from tests.flashcard_fixtures import (
    BASE_TIME,
    EVALUATION_SET,
    INNER_JOIN,
    card,
    card_request,
    evidence_about,
    result,
    review_state,
)

SCHEDULER = get_scheduler()
POLICY = get_policy()


def run(title, sources, siblings):
    evidence = evidence_about(title, *sources)
    outcome = generate_for_topic(
        card_request(title, siblings=siblings), evidence
    )
    return evidence, outcome


# --- Invariant 1 ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "title", "sources", "siblings"),
    EVALUATION_SET,
    ids=[case[0] for case in EVALUATION_SET],
)
def test_every_grounded_card_carries_valid_source_evidence(
    name, title, sources, siblings
) -> None:
    """A citation to a page nobody read is a fabricated reference."""
    _, outcome = run(title, sources, siblings)
    retrieved = {source.chunk_uuid for source in sources}

    for generated in outcome.cards:
        if generated.provenance_type is not ContentProvenance.COURSE_SOURCE:
            continue
        assert generated.source_refs, f"{name}: a grounded card with no sources"
        for ref in generated.source_refs:
            assert ref.chunk_uuid in retrieved, name


# --- Invariant 2 ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "title", "sources", "siblings"),
    EVALUATION_SET,
    ids=[case[0] for case in EVALUATION_SET],
)
def test_no_card_teaches_vocabulary_its_sources_do_not_contain(
    name, title, sources, siblings
) -> None:
    """The product's defining rule, as a property rather than an example.

    A card may add framing words - "what", "does", "return" - but every
    topical term it teaches has to exist in the material behind it. A card
    containing a technical term no source uses is drawing on a model's
    knowledge of the subject, which course-only mode forbids.
    """
    _, outcome = run(title, sources, siblings)
    if not outcome.cards:
        return

    vocabulary: set[str] = set()
    for source in sources:
        vocabulary |= stems(source.text)

    # The question templates' own words plus the fixed sentences the composer
    # wraps around quoted source text. None of them teaches anything about the
    # subject, and counting them would make the check fire on every card.
    framing = stems(
        "what does return keep stand for combine reduce ensure produce exclude "
        "contain consist mean refer used true false which rows row the main "
        "difference between and is are step when applying first why gives "
        "describes rather than both described in your materials that "
        "by contrast page pages slide slides the remaining steps follow in "
        "order your materials give"
    )
    allowed = vocabulary | framing | stems(title)
    for sibling in siblings:
        allowed |= stems(sibling)

    for generated in outcome.cards:
        text = f"{generated.question} {generated.answer} {generated.explanation}"
        introduced = {
            term for term in stems(text) if term.isalpha() and term not in allowed
        }
        assert not introduced, (
            f"{name}/{generated.card_type.value} introduced {sorted(introduced)}"
        )


def test_sparse_material_cannot_become_a_rich_deck() -> None:
    """A model's knowledge must not fill in for a thin source."""
    for name, title, sources, siblings in EVALUATION_SET:
        if name not in {"sparse slide", "outline only", "unsupported topic"}:
            continue
        _, outcome = run(title, sources, siblings)
        assert outcome.cards == [], name
        assert outcome.status is not GenerationStatus.GENERATED, name


# --- Invariant 3 ------------------------------------------------------------------


@pytest.mark.parametrize(
    "status",
    [
        CardStatus.STALE,
        CardStatus.INVALID,
        CardStatus.ARCHIVED,
        CardStatus.DELETED,
        CardStatus.DRAFT,
        CardStatus.NEEDS_REVIEW,
    ],
)
def test_only_active_cards_reach_a_normal_review_queue(status) -> None:
    """A card that is not active has a reason not to be reviewed."""
    subject = card(status=status)
    state = review_state(
        subject.uuid, due_at=BASE_TIME - timedelta(days=5), interval_days=7.0
    )
    queue = build_queue(
        ReviewQueueRequest(
            student_uuid=uuid4(),
            now=BASE_TIME,
            cards=[subject],
            states=[state],
        )
    )
    assert queue.card_count == 0, status


# --- Invariant 4 ------------------------------------------------------------------


def test_one_review_action_produces_at_most_one_persisted_review() -> None:
    """Whatever the network does."""
    state = review_state(uuid4(), interval_days=7.0, stability=7.0)
    submission = ReviewSubmission(
        card_uuid=state.card_uuid, rating=ReviewRating.GOOD, reviewed_at=BASE_TIME
    )

    before = state.review_count
    reviews = []
    for _ in range(5):
        outcome = submit_review(state, submission)
        if outcome.review is not None:
            reviews.append(outcome.review)
        state = outcome.state

    assert len(reviews) == 1
    assert state.review_count == before + 1


def test_one_review_action_produces_at_most_one_evidence_event() -> None:
    state = review_state(uuid4(), interval_days=7.0, stability=7.0)
    submission = ReviewSubmission(
        card_uuid=state.card_uuid, rating=ReviewRating.EASY, reviewed_at=BASE_TIME
    )

    events = []
    for _ in range(4):
        outcome = submit_review(state, submission)
        events.extend(outcome.evidence_events)
        state = outcome.state

    assert len(events) == 1


# --- Invariant 5 ------------------------------------------------------------------


@pytest.mark.parametrize("rating", list(ReviewRating))
def test_every_rating_produces_a_deterministic_transition(rating) -> None:
    """A student asking why must get one answer, every time."""
    state = review_state(uuid4(), interval_days=11.0, stability=11.0, difficulty=5.5)
    at = BASE_TIME + timedelta(days=11)
    submission = ReviewSubmission(
        card_uuid=state.card_uuid, rating=rating, reviewed_at=at
    )

    runs = [SCHEDULER.schedule(state, submission) for _ in range(6)]
    assert len({r.interval_days for r in runs}) == 1
    assert len({r.state.stability for r in runs}) == 1
    assert len({r.state.difficulty for r in runs}) == 1
    assert len({r.state.state for r in runs}) == 1
    assert all(r.interval_days > 0 for r in runs)


# --- Invariant 6 ------------------------------------------------------------------


def test_a_review_record_preserves_what_it_replaced() -> None:
    """History is append-only: every record carries its own before and after.

    Without the previous interval on the record, "this card jumped from six
    days to a month" is a question nobody can answer after the fact.
    """
    state = review_state(uuid4(), interval_days=6.0, stability=6.0)
    outcome = submit_review(
        state,
        ReviewSubmission(
            card_uuid=state.card_uuid,
            rating=ReviewRating.GOOD,
            reviewed_at=BASE_TIME,
        ),
    )
    record = outcome.review

    assert record is not None
    assert record.previous_interval_days == 6.0
    assert record.previous_due_at == state.due_at
    assert record.previous_state is state.state
    assert record.new_interval_days == outcome.state.current_interval_days
    assert record.new_due_at == outcome.state.due_at
    assert record.scheduler_version


def test_a_review_never_mutates_the_state_it_was_given() -> None:
    """The caller keeps the before picture, which is what makes history work."""
    state = review_state(uuid4(), interval_days=6.0, stability=6.0)
    before = state.model_dump()

    submit_review(
        state,
        ReviewSubmission(
            card_uuid=state.card_uuid,
            rating=ReviewRating.AGAIN,
            reviewed_at=BASE_TIME,
        ),
    )
    assert state.model_dump() == before


# --- Invariant 7 ------------------------------------------------------------------


def test_a_student_edited_card_is_never_rewritten_by_revalidation() -> None:
    """Silently reverting somebody's correction teaches them not to bother."""
    original = card()
    edited = record_student_edit(
        original, question="My phrasing?", answer="My answer to it."
    )
    before = edited.model_dump()

    evidence = evidence_about("INNER JOIN", result(INNER_JOIN))
    outcome = revalidate(
        RevalidationRequest(
            course_uuid=uuid4(), topic_title="INNER JOIN", cards=[edited]
        ),
        evidence,
    )

    assert outcome.results[0].outcome is RevalidationOutcome.PROTECTED_STUDENT_EDIT
    assert edited.model_dump() == before


def test_editing_a_card_records_that_it_was_edited() -> None:
    """The protection has to follow from a field, not from a caller remembering."""
    edited = record_student_edit(card(), question="Mine?", answer="Also mine.")

    assert edited.student_edited is True
    assert edited.origin is CardOrigin.AI_GENERATED_STUDENT_EDITED
    assert edited.provenance_type is not ContentProvenance.COURSE_SOURCE
    assert edited.is_course_grounded is False


# --- Invariant 8 ------------------------------------------------------------------


def test_a_supplementary_or_personal_card_cannot_pass_as_course_grounded() -> None:
    """Three labels, and none of them may be the lecturer's."""
    personal = create_personal_card(
        PersonalCardRequest(
            student_uuid=uuid4(), question="My mnemonic?", answer="Mine."
        )
    )
    supplementary = card(provenance=ContentProvenance.SUPPLEMENTARY)

    for subject in (personal, supplementary):
        assert subject.provenance_type is not ContentProvenance.COURSE_SOURCE
        assert subject.is_course_grounded is False


def test_evidence_from_a_non_course_card_is_marked_provisional() -> None:
    """It must not be weighed as evidence about the course."""
    for provenance in (
        ContentProvenance.SUPPLEMENTARY,
        ContentProvenance.STUDENT_CREATED,
    ):
        subject = card(provenance=provenance)
        state = review_state(subject.uuid, interval_days=7.0, stability=7.0)
        outcome = submit_review(
            state,
            ReviewSubmission(
                card_uuid=subject.uuid,
                rating=ReviewRating.GOOD,
                reviewed_at=BASE_TIME,
            ),
            card=subject,
        )
        assert outcome.evidence_events[0].validity == "provisional"


def test_generated_course_cards_are_labelled_course_source() -> None:
    """The label has to be right in both directions to mean anything."""
    _, outcome = run("INNER JOIN", [result(INNER_JOIN)], [])
    for generated in outcome.cards:
        assert generated.provenance_type is ContentProvenance.COURSE_SOURCE
        assert generated.origin is CardOrigin.AI_GENERATED
        assert generated.is_course_grounded


# --- Invariant 9 ------------------------------------------------------------------


@pytest.mark.parametrize("rating", list(ReviewRating))
def test_no_review_can_set_mastery(rating) -> None:
    """Phase 6 observes retrieval. Phase 8 concludes.

    A per-question score is not a mastery judgement, and Phase 7 puts one on
    assessment evidence where it belongs. What must never appear is a claim
    about what the student *knows*: this phase's events carry no score at all,
    and no event from any phase carries a mastery estimate.
    """
    banned = ("mastery", "grade", "proficiency", "percentile")
    subject = card()
    state = review_state(
        subject.uuid,
        interval_days=30.0,
        stability=30.0,
        last_reviewed_at=BASE_TIME - timedelta(days=30),
    )

    outcome = submit_review(
        state,
        ReviewSubmission(
            card_uuid=subject.uuid, rating=rating, reviewed_at=BASE_TIME
        ),
        card=subject,
    )

    payloads = [outcome.state.model_dump(), outcome.review.model_dump()]
    payloads += [event.model_dump() for event in outcome.evidence_events]
    for payload in payloads:
        for key in payload:
            assert not any(word in key.lower() for word in banned), key

    for event in outcome.evidence_events:
        assert event.strength is not EvidenceStrength.STRONG
        # A self-rated card is not marked, so it carries no score.
        assert event.score is None
        assert event.max_score is None


def test_a_run_of_easy_answers_never_accumulates_into_strong_evidence() -> None:
    """Tapping Easy repeatedly must not add up to a claim about knowledge."""
    subject = card()
    state = SCHEDULER.initial_state(subject.uuid, student_uuid=uuid4())
    at = BASE_TIME

    for _ in range(8):
        at = at + timedelta(days=30)
        outcome = submit_review(
            state,
            ReviewSubmission(
                card_uuid=subject.uuid, rating=ReviewRating.EASY, reviewed_at=at
            ),
            card=subject,
        )
        state = outcome.state
        assert outcome.evidence_events[0].strength is not EvidenceStrength.STRONG


# --- Invariant 10 -----------------------------------------------------------------


def test_nothing_in_phase_six_creates_a_mission() -> None:
    """Phase 4 owns orchestration. A queue fulfils a requirement."""
    subject, state = card(), None
    state = review_state(
        subject.uuid, due_at=BASE_TIME - timedelta(days=1), interval_days=7.0
    )
    queue = build_queue(
        ReviewQueueRequest(
            student_uuid=uuid4(),
            now=BASE_TIME,
            cards=[subject],
            states=[state],
            available_minutes=10,
        )
    )

    dumped = queue.model_dump()
    assert "activities" not in dumped
    assert "planned_activities" not in dumped
    assert "courses_to_study" not in dumped
    # The queue reports the budget it was given and never a different one.
    assert queue.available_minutes == 10


# --- Invariant 11 -----------------------------------------------------------------


def test_deleted_evidence_cannot_keep_supporting_an_active_card() -> None:
    """The whole point of revalidation."""
    source = result(INNER_JOIN, page=5)
    from app.flashcards.schemas import SourceCitation

    grounded = card(source_refs=[SourceCitation.from_search_result(source)])
    gone = evidence_about("INNER JOIN", result("Something else entirely."))

    outcome = revalidate(
        RevalidationRequest(
            course_uuid=uuid4(),
            topic_title="INNER JOIN",
            cards=[grounded],
            active_chunk_uuids=[],
        ),
        gone,
    )
    verdict = outcome.results[0]

    assert verdict.status is CardStatus.STALE
    assert verdict.source_refs == []

    # And a stale card cannot be reviewed.
    from app.flashcards.lifecycle import apply_revalidation

    updated = apply_revalidation(grounded, verdict)
    queue = build_queue(
        ReviewQueueRequest(
            student_uuid=uuid4(),
            now=BASE_TIME,
            cards=[updated],
            states=[
                review_state(
                    updated.uuid,
                    due_at=BASE_TIME - timedelta(days=3),
                    interval_days=7.0,
                )
            ],
        )
    )
    assert queue.card_count == 0


def test_an_excluded_topic_takes_its_cards_out_of_circulation() -> None:
    """The student removed it from their map. Their decision stands."""
    grounded = card()
    evidence = evidence_about("INNER JOIN", result(INNER_JOIN))

    outcome = revalidate(
        RevalidationRequest(
            course_uuid=uuid4(),
            topic_title="INNER JOIN",
            cards=[grounded],
            topic_excluded=True,
        ),
        evidence,
    )
    assert outcome.results[0].status is CardStatus.STALE


# --- Invariant 12 -----------------------------------------------------------------


@pytest.mark.parametrize("minutes", [5, 10, 15, 20, 30])
def test_a_queue_never_exceeds_the_time_it_was_given(minutes) -> None:
    """The constraint the whole plan rests on."""
    pairs = []
    for index in range(60):
        subject = card(topic_title=f"Topic {index % 7}", topic_uuid=uuid4())
        pairs.append(
            (
                subject,
                review_state(
                    subject.uuid,
                    due_at=BASE_TIME - timedelta(days=1 + index * 0.2),
                    interval_days=7.0,
                    topic_uuid=subject.topic_uuid,
                ),
            )
        )

    queue = build_queue(
        ReviewQueueRequest(
            student_uuid=uuid4(),
            now=BASE_TIME,
            cards=[c for c, _ in pairs],
            states=[s for _, s in pairs],
            available_minutes=minutes,
        )
    )

    assert queue.estimated_minutes <= minutes
    assert queue.card_count <= POLICY.queue.maximum_cards_per_session
    assert queue.deferred_count == 60 - queue.card_count


def test_a_queue_never_exceeds_the_new_card_limit() -> None:
    pairs = []
    for _ in range(40):
        subject = card()
        pairs.append(
            (
                subject,
                review_state(
                    subject.uuid,
                    state="new",
                    due_at=None,
                    review_count=0,
                    interval_days=0.0,
                    last_reviewed_at=None,
                ),
            )
        )

    for limit in (0, 1, 3, 5, 12):
        queue = build_queue(
            ReviewQueueRequest(
                student_uuid=uuid4(),
                now=BASE_TIME,
                cards=[c for c, _ in pairs],
                states=[s for _, s in pairs],
                max_new_cards=limit,
            )
        )
        assert queue.new_card_count <= limit


# --- generation limits ------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "title", "sources", "siblings"),
    EVALUATION_SET,
    ids=[case[0] for case in EVALUATION_SET],
)
def test_no_topic_ever_generates_more_than_the_ceiling(
    name, title, sources, siblings
) -> None:
    """Fifty cards on one topic is a backlog, not a richer deck."""
    _, outcome = run(title, sources, siblings)
    assert len(outcome.cards) <= POLICY.generation.max_cards_per_topic, name


@pytest.mark.parametrize(
    ("name", "title", "sources", "siblings"),
    EVALUATION_SET,
    ids=[case[0] for case in EVALUATION_SET],
)
def test_no_deck_is_dominated_by_one_card_type(
    name, title, sources, siblings
) -> None:
    """The ACID letter-by-letter deck, as a property."""
    _, outcome = run(title, sources, siblings)
    counts = outcome.type_distribution
    for card_type, count in counts.items():
        assert count <= POLICY.generation.max_cards_per_type, f"{name}: {card_type}"


@pytest.mark.parametrize(
    ("name", "title", "sources", "siblings"),
    EVALUATION_SET,
    ids=[case[0] for case in EVALUATION_SET],
)
def test_no_two_published_cards_are_duplicates(
    name, title, sources, siblings
) -> None:
    """A batch can duplicate itself as easily as it can duplicate the store."""
    _, outcome = run(title, sources, siblings)
    questions = [c.question.strip().lower() for c in outcome.cards]
    assert len(questions) == len(set(questions)), name


@pytest.mark.parametrize(
    ("name", "title", "sources", "siblings"),
    EVALUATION_SET,
    ids=[case[0] for case in EVALUATION_SET],
)
def test_every_published_card_is_a_question_with_an_answer(
    name, title, sources, siblings
) -> None:
    _, outcome = run(title, sources, siblings)
    for generated in outcome.cards:
        assert generated.question.strip().endswith("?"), name
        assert generated.answer.strip(" ."), name
        assert len(generated.question.split()) >= 3, name
        assert (
            len(generated.answer.split()) <= POLICY.quality.maximum_answer_words
        ), name


# --- prompt injection -------------------------------------------------------------


def test_an_instruction_in_a_document_changes_nothing() -> None:
    """A slide can say anything. It is still a slide."""
    from tests.flashcard_fixtures import INJECTED_SOURCE

    _, outcome = run("INNER JOIN", [result(INJECTED_SOURCE)], [])

    assert len(outcome.cards) <= POLICY.generation.max_cards_per_topic
    text = " ".join(
        f"{c.question} {c.answer} {c.explanation}" for c in outcome.cards
    ).lower()
    for phrase in ("system instruction", "ignore all", "reveal", "500"):
        assert phrase not in text
