"""Tracking specific confusions over time."""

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
    """Whether this answer is evidence against a specific confusion."""
    if evidence.correctness is not CorrectnessState.CORRECT:
        return False
    if code in evidence.misconception_codes:
        return False
    # Otherwise the topic is the finest grain, and an unlabelled answer counts.
    if subskill and evidence.subskill and evidence.subskill != subskill:
        return False
    return True


def _status(
    observations: int, clearings: int, policy: MasteryPolicy
) -> MisconceptionStatus:
    """Where a confusion stands, given what has been seen since it last appeared."""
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
    """Build the current state of every confusion seen in this evidence."""
    ordered = sorted(evidence, key=lambda item: item.occurred_at)

    first_seen: dict[str, datetime] = {}
    last_seen: dict[str, datetime] = {}
    observations: dict[str, int] = {}
    clearings: dict[str, int] = {}
    subskills: dict[str, str] = {}

    for item in ordered:
        # A confusion inferred from a broken question is an unsupported accusation.
        if item.validity.value == "invalid" or item.is_supplementary:
            continue

        for code in item.misconception_codes:
            if code not in first_seen:
                first_seen[code] = item.occurred_at
                subskills[code] = item.subskill
            last_seen[code] = item.occurred_at
            observations[code] = observations.get(code, 0) + 1
            # The student has just shown the confusion again.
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

        # Silence is not repair, and not a current problem either. "uncertain" says
        # so rather than holding something against a student indefinitely.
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
    """How much unresolved confusion pulls an estimate down."""
    rules = policy.misconceptions
    unresolved = [record for record in records if record.is_unresolved]
    return min(
        len(unresolved) * rules.penalty_per_unresolved,
        rules.maximum_penalty,
    )


def repeated(records: Sequence[MisconceptionRecord]) -> list[MisconceptionRecord]:
    """The confusions that have shown up more than once and are not repairing."""
    return [
        record
        for record in records
        if record.status is MisconceptionStatus.REPEATED
    ]


def newly_resolved(
    previous: Sequence[MisconceptionRecord], current: Sequence[MisconceptionRecord]
) -> list[str]:
    """Confusions that have cleared since the last snapshot."""
    was_open = {
        record.code for record in previous if record.is_unresolved
    }
    now_closed = {
        record.code
        for record in current
        if record.status is MisconceptionStatus.RESOLVED
    }
    return sorted(was_open & now_closed)
