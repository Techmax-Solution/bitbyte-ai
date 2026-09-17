"""Reconciling a new proposal against the map the student confirmed.

Laravel owns the confirmed map. This module takes a freshly generated proposal
and makes it defer to that ownership before anyone sees it, then reports what
actually changed.

Three protections, in order of how badly their absence would hurt:

**An exclusion is permanent until the student lifts it.** A topic they removed
stays removed however much new material arrives naming it. When the new evidence
is genuinely good, the service may say so and ask them to reconsider, but it
never puts the topic back itself.

**A rename survives regeneration.** The student's title always wins. A rename is
only suggested when they never touched the title themselves.

**Order and grouping survive too**, for the same reason: they are decisions, not
observations.

What the module adds on top is the report. A student who confirmed a map and
then uploaded three more files wants to know what changed, not to re-read a
hundred topics. So each difference becomes one `MapChange` carrying the evidence
behind it, including the uncomfortable ones: coverage that got worse because a
material was deleted, and sources that started disagreeing.
"""

from __future__ import annotations

import structlog

from app.course_intelligence.identity import TopicMatch, match_topics
from app.course_intelligence.schemas import (
    ChangeType,
    ConfirmedMap,
    ConfirmedTopic,
    CourseMapProposal,
    CoverageStatus,
    MapChange,
    ProposedTopic,
    ReviewFlag,
    ScopeStatus,
)

logger = structlog.get_logger(__name__)

# How much teaching material a topic needs before it is worth asking a student
# to reconsider having removed it. Anything weaker is nagging.
RECONSIDER_AT = {CoverageStatus.STRONG, CoverageStatus.ADEQUATE}

# A ladder for comparing coverage between runs. Conflicting and low-confidence
# sit level with mention-only rather than on their own rungs: all three mean the
# topic cannot be learned from the material yet, for different reasons, and the
# reasons are reported separately as their own changes.
_COVERAGE_RANK = {
    CoverageStatus.MISSING: 0,
    CoverageStatus.MENTION_ONLY: 1,
    CoverageStatus.LOW_CONFIDENCE: 1,
    CoverageStatus.CONFLICTING: 1,
    CoverageStatus.LIMITED: 2,
    CoverageStatus.ADEQUATE: 3,
    CoverageStatus.STRONG: 4,
}


def _fingerprints(topic: ProposedTopic) -> set[str]:
    return set(topic.evidence_fingerprints)


def _confirmed_fingerprints(topic: ConfirmedTopic) -> set[str]:
    if topic.evidence_fingerprints:
        return set(topic.evidence_fingerprints)
    return {str(uuid) for uuid in topic.source_unit_uuids}


def _apply_student_decisions(topic: ProposedTopic, match: TopicMatch) -> None:
    """Let the confirmed record overrule the proposal, in place.

    Title, position and grouping are the student's. Coverage and scope are not:
    those are observations about the material, and the whole point of
    regenerating is to refresh them.
    """
    topic.title = match.confirmed.title
    topic.sequence = match.confirmed.sequence
    if match.confirmed.origin_key:
        topic.origin_key = match.confirmed.origin_key


def _coverage_changes(
    topic: ProposedTopic, confirmed: ConfirmedTopic
) -> list[MapChange]:
    """Report how the evidence for one topic moved since it was confirmed."""
    previous = confirmed.coverage_status
    current = topic.coverage.status
    if previous is None or previous == current:
        return []

    changes: list[MapChange] = []

    # A contradiction appearing or clearing is its own event, reported whatever
    # happened to the coverage rank, because it needs a different response from
    # the student: they have to decide which source is right.
    if current is CoverageStatus.CONFLICTING:
        changes.append(
            MapChange(
                change_type=ChangeType.CONFLICT_DETECTED,
                topic_uuid=topic.uuid,
                topic_title=topic.title,
                before=previous.value,
                after=current.value,
                reason="Your sources now disagree about this topic.",
                source_refs=topic.coverage.conflicting_refs,
            )
        )
    elif previous is CoverageStatus.CONFLICTING:
        changes.append(
            MapChange(
                change_type=ChangeType.CONFLICT_RESOLVED,
                topic_uuid=topic.uuid,
                topic_title=topic.title,
                before=previous.value,
                after=current.value,
                reason="Your sources no longer disagree about this topic.",
            )
        )

    before = _COVERAGE_RANK.get(previous, 0)
    after = _COVERAGE_RANK.get(current, 0)
    if after > before:
        changes.append(
            MapChange(
                change_type=ChangeType.COVERAGE_IMPROVED,
                topic_uuid=topic.uuid,
                topic_title=topic.title,
                before=previous.value,
                after=current.value,
                reason="New material covers this topic better than before.",
                source_refs=topic.coverage.supporting_refs[:3],
            )
        )
    elif after < before:
        changes.append(
            MapChange(
                change_type=ChangeType.COVERAGE_REDUCED,
                topic_uuid=topic.uuid,
                topic_title=topic.title,
                before=previous.value,
                after=current.value,
                reason=(
                    "Less material supports this topic than when you confirmed "
                    "it. A source may have been removed."
                ),
            )
        )

    return changes


def _source_changes(
    topic: ProposedTopic, confirmed: ConfirmedTopic
) -> list[MapChange]:
    """Report evidence that appeared or disappeared under a topic."""
    previous = _confirmed_fingerprints(confirmed)
    if not previous:
        return []

    current = _fingerprints(topic)
    if not current:
        return []

    changes: list[MapChange] = []
    if current - previous:
        changes.append(
            MapChange(
                change_type=ChangeType.SOURCE_ADDED,
                topic_uuid=topic.uuid,
                topic_title=topic.title,
                reason=f"{len(current - previous)} new place(s) cover this topic.",
                source_refs=topic.coverage.supporting_refs[:3],
            )
        )
    if previous - current:
        changes.append(
            MapChange(
                change_type=ChangeType.SOURCE_REMOVED,
                topic_uuid=topic.uuid,
                topic_title=topic.title,
                reason=(
                    f"{len(previous - current)} place(s) that covered this topic "
                    "are no longer in your materials."
                ),
            )
        )
    return changes


def _exclusion_change(
    topic: ProposedTopic, confirmed: ConfirmedTopic
) -> MapChange | None:
    """Ask about an exclusion only when there is now something real to study.

    The topic is not reinstated. Suggesting is the most the service may do with
    a decision the student made.
    """
    if topic.coverage.status not in RECONSIDER_AT:
        return None

    return MapChange(
        change_type=ChangeType.RECONSIDER_EXCLUSION,
        topic_uuid=topic.uuid,
        topic_title=confirmed.title,
        before="excluded",
        after=topic.coverage.status.value,
        reason=(
            "You removed this topic, and your new materials now teach it. It is "
            "still excluded unless you add it back."
        ),
        source_refs=topic.coverage.supporting_refs[:3],
    )


def reconcile(
    proposal: CourseMapProposal, confirmed: ConfirmedMap
) -> CourseMapProposal:
    """Make a proposal defer to the confirmed map, and report the differences.

    Returns the same proposal object, edited in place, with `changes` filled in
    and every excluded topic taken back out of the topic list.
    """
    matches = match_topics(proposal.topics, confirmed)
    by_proposed_uuid = {str(m.proposed.uuid): m for m in matches.values()}

    changes: list[MapChange] = []
    kept: list[ProposedTopic] = []

    for topic in proposal.topics:
        match = by_proposed_uuid.get(str(topic.uuid))

        if match is None:
            changes.append(
                MapChange(
                    change_type=ChangeType.TOPIC_ADDED,
                    topic_uuid=topic.uuid,
                    topic_title=topic.title,
                    after=topic.title,
                    reason="This topic was not in your confirmed map.",
                    source_refs=topic.source_refs[:3],
                )
            )
            kept.append(topic)
            continue

        if match.confirmed.excluded:
            # Dropped from the proposal entirely rather than returned as
            # not_in_scope, so nothing downstream can mistake it for something
            # to study.
            reconsider = _exclusion_change(topic, match.confirmed)
            if reconsider is not None:
                changes.append(reconsider)
            continue

        original_title = topic.title
        _apply_student_decisions(topic, match)

        # A rename is only ever *suggested*, and only to someone who has not
        # already made the title their own.
        if original_title != match.confirmed.title:
            if match.confirmed.student_edited:
                topic.review_flags.append(ReviewFlag.POSSIBLE_DUPLICATE)
            else:
                changes.append(
                    MapChange(
                        change_type=ChangeType.TOPIC_RENAME_SUGGESTED,
                        topic_uuid=topic.uuid,
                        topic_title=match.confirmed.title,
                        before=match.confirmed.title,
                        after=original_title,
                        reason="Your materials now name this topic differently.",
                        source_refs=topic.source_refs[:2],
                    )
                )

        changes.extend(_coverage_changes(topic, match.confirmed))
        changes.extend(_source_changes(topic, match.confirmed))
        kept.append(topic)

    matched_confirmed = {str(m.confirmed.uuid) for m in matches.values()}
    for existing in confirmed.topics:
        if existing.excluded or str(existing.uuid) in matched_confirmed:
            continue
        # Never removed here. A topic can vanish from a proposal because a file
        # failed to index this run, and deleting the student's work over a
        # transient extraction failure is not a trade worth making.
        changes.append(
            MapChange(
                change_type=ChangeType.TOPIC_REMOVAL_SUGGESTED,
                topic_uuid=existing.uuid,
                topic_title=existing.title,
                before=existing.title,
                reason=(
                    "Nothing in your current materials supports this topic. It "
                    "has been kept."
                ),
            )
        )

    proposal.topics = kept
    proposal.changes = changes

    logger.info(
        "diff.reconciled",
        confirmed_topics=len(confirmed.topics),
        proposed_topics=len(kept),
        matched=len(matches),
        changes=len(changes),
        change_types=sorted({c.change_type.value for c in changes}),
    )
    return proposal


def excluded_from(confirmed: ConfirmedMap | None) -> set[str]:
    """Origin keys the student removed, for the scope layer to honour early.

    Reconciliation drops excluded topics at the end of generation, but assessing
    coverage for something the student deleted is wasted retrieval work, so the
    keys are also handed to `build_context` at the start.
    """
    if confirmed is None:
        return set()
    return confirmed.excluded_origin_keys


def scope_after_exclusion(
    topic: ProposedTopic, confirmed: ConfirmedMap | None
) -> ScopeStatus:
    """The scope a topic should carry once the student's exclusions are applied."""
    if confirmed is None:
        return topic.scope_status
    existing = confirmed.by_origin_key(topic.origin_key)
    if existing is not None and existing.excluded:
        return ScopeStatus.NOT_IN_SCOPE
    return topic.scope_status
