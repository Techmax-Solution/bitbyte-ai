"""Tracking specific confusions over time.

A misconception here is a statement about a pattern in answers - "responses
about LEFT JOIN keep describing INNER JOIN behaviour" - and never a statement
about a person. The distinction is not decorative. A system that accumulated
misconceptions without ever clearing them would be building a permanent record
of somebody's worst moments and calling it a learner profile.

So two rules shape this module.

**Every misconception must be able to reach `resolved`.** The path out is
demonstrated: correct answers on the same ground, after the last observation.
Not a timer, not a click, not an assurance.

**Nothing is deleted.** A resolved misconception keeps its history, because the
fact that a student worked through a confusion is worth more than the fact that
they once had it.

Phase 8 aggregates and reports. It does not decide what to do about a
misconception - that is an adaptation signal, and Phase 4 decides whether there
is time for it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from uuid import UUID

from app.mastery.policy import MasteryPolicy
from app.mastery.schemas import (
    LearningEvidence,
    MisconceptionRecord,
    MisconceptionStatus,
)
from app.tutor.schemas import CorrectnessState


def _clears(evidence: LearningEvidence, code: str, subskill: str) -> bool:
    """Whether this answer is evidence against a specific confusion.

    Correct, on the same ground, and not itself displaying the confusion.
    Deliberately strict about what counts as "the same ground": a correct answer
    about something unrelated says nothing about whether a student still
    confuses two kinds of join.
    """
    if evidence.correctness is not CorrectnessState.CORRECT:
        return False
    if code in evidence.misconception_codes:
        return False
    # Same subskill where the course map gives one; otherwise the topic is the
    # finest grain available and an unlabelled correct answer counts.
    if subskill and evidence.subskill and evidence.subskill != subskill:
        return False
    return True


def _status(
    observations: int, clearings: int, policy: MasteryPolicy
) -> MisconceptionStatus:
    """Where a confusion stands, given what has been seen since it last appeared.

    Getting it right once immediately after being corrected is the weakest
    possible evidence that the confusion has gone, so one clearing answer means
    `repairing` rather than `resolved`.
    """
    rules = policy.misconceptions
    if clearings >= rules.clearing_threshold:
        return MisconceptionStatus.RESOLVED
    if clearings >= rules.repairing_threshold:
        return MisconceptionStatus.REPAIRING
    if observations >= rules.repeated_threshold:
        return MisconceptionStatus.REPEATED
    return MisconceptionStatus.OBSERVED


def aggregate(
    evidence: Sequence[LearningEvidence],
    now: datetime,
    policy: MasteryPolicy,
    topic_uuid: UUID | None = None,
) -> list[MisconceptionRecord]:
    """Build the current state of every confusion seen in this evidence.

    Walks the evidence in time order so that clearing answers only count when
    they come *after* the observation they are supposed to clear. Counting them
    in any order would let a correct answer from last month resolve a confusion
    observed this morning.
    """
    ordered = sorted(evidence, key=lambda item: item.occurred_at)

    first_seen: dict[str, datetime] = {}
    last_seen: dict[str, datetime] = {}
    observations: dict[str, int] = {}
    clearings: dict[str, int] = {}
    subskills: dict[str, str] = {}

    for item in ordered:
        # Invalid evidence must not create or sustain a misconception: a
        # confusion inferred from a broken question is an accusation the
        # evidence does not support.
        if item.validity.value == "invalid" or item.is_supplementary:
            continue

        for code in item.misconception_codes:
            if code not in first_seen:
                first_seen[code] = item.occurred_at
                subskills[code] = item.subskill
            last_seen[code] = item.occurred_at
            observations[code] = observations.get(code, 0) + 1
            # A fresh observation undoes progress towards resolution. The
            # student has just shown the confusion again.
            clearings[code] = 0

        for code in list(observations):
            if code in item.misconception_codes:
                continue
            if _clears(item, code, subskills.get(code, "")):
                clearings[code] = clearings.get(code, 0) + 1

    records: list[MisconceptionRecord] = []
    stale_cutoff = now - timedelta(days=policy.misconceptions.stale_after_days)

    for code, count in sorted(observations.items()):
        cleared = clearings.get(code, 0)
        status = _status(count, cleared, policy)
        seen_at = last_seen.get(code)

        # Long silence is not proof of repair, but it is not evidence of a
        # current problem either. `uncertain` says exactly that rather than
        # holding something against a student indefinitely.
        if (
            status in {MisconceptionStatus.OBSERVED, MisconceptionStatus.REPEATED}
            and seen_at is not None
            and seen_at < stale_cutoff
        ):
            status = MisconceptionStatus.UNCERTAIN

        records.append(
            MisconceptionRecord(
                code=code,
                status=status,
                observation_count=count,
                clearing_count=cleared,
                first_observed_at=first_seen.get(code),
                last_observed_at=seen_at,
                resolved_at=(
                    now if status is MisconceptionStatus.RESOLVED else None
                ),
                topic_uuid=topic_uuid,
                subskill=subskills.get(code, ""),
            )
        )
    return records


def penalty(records: Sequence[MisconceptionRecord], policy: MasteryPolicy) -> float:
    """How much unresolved confusion pulls an estimate down.

    Capped, because a student with several open confusions on a topic they are
    actively learning is normal, and an uncapped penalty would drive the
    estimate to zero exactly when they are doing the work.

    `uncertain` and `resolved` cost nothing. Only confusion the evidence says is
    still live counts.
    """
    rules = policy.misconceptions
    unresolved = [record for record in records if record.is_unresolved]
    return min(
        len(unresolved) * rules.penalty_per_unresolved,
        rules.maximum_penalty,
    )


def repeated(records: Sequence[MisconceptionRecord]) -> list[MisconceptionRecord]:
    """The confusions that have shown up more than once and are not repairing.

    These are what justify a repair signal. A single observation is a bad
    moment; a pattern is something to teach into.
    """
    return [
        record
        for record in records
        if record.status is MisconceptionStatus.REPEATED
    ]


def newly_resolved(
    previous: Sequence[MisconceptionRecord], current: Sequence[MisconceptionRecord]
) -> list[str]:
    """Confusions that have cleared since the last snapshot.

    Worth reporting: a student who has worked through a confusion should be
    told, and it is one of the few unambiguously good things this model can say.
    """
    was_open = {
        record.code for record in previous if record.is_unresolved
    }
    now_closed = {
        record.code
        for record in current
        if record.status is MisconceptionStatus.RESOLVED
    }
    return sorted(was_open & now_closed)
