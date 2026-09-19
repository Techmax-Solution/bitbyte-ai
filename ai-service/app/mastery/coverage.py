"""How much of a topic the evidence actually reaches.

A topic is not one thing. SQL Joins is INNER JOIN, LEFT JOIN, RIGHT JOIN and
join conditions, and a student can be reliable on the first and have shown
nothing at all on the rest. A model that cannot represent that will report the
average and call the topic half-known, which is true of nothing in particular.

Two failures this module exists to prevent.

**False averaging.** INNER JOIN at 100% and LEFT JOIN at 20% is not SQL Joins at
60%. The 20% may rest on one question; the 100% may rest on twelve. Averaging
throws away the difference between "weak" and "barely looked at", which are the
two cases a student most needs told apart.

**Strong from one corner.** Extensive evidence on INNER JOIN and none on the
rest of the topic cannot make the whole topic Strong. Coverage is what holds
the state down until the evidence spreads.

And one distinction kept deliberately separate from both: **source coverage is
not mastery coverage.** Whether the uploaded material explains a topic (Phase 3)
and whether the student has demonstrated they understand it (here) are different
questions with different answers. A topic can be thoroughly taught and entirely
unassessed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.mastery.policy import MasteryPolicy
from app.mastery.schemas import (
    Confidence,
    LearningEvidence,
    MasteryState,
    SubskillMastery,
)


@dataclass(frozen=True)
class CoverageReport:
    """Which parts of a topic the evidence touches.

    `expected` comes from the confirmed course map. When the map names no
    subskills the topic is treated as a single unit - inventing structure the
    course does not have would manufacture gaps nobody can close.
    """

    expected: tuple[str, ...] = ()
    evidenced: tuple[str, ...] = ()
    uncovered: tuple[str, ...] = ()
    ratio: float = 1.0
    # True when the course map lists parts of this topic the student has never
    # been asked about, which is the condition that holds a state down.
    has_gaps: bool = False
    # True when new material widened the topic since the evidence was gathered.
    scope_expanded: bool = False

    @property
    def is_structured(self) -> bool:
        return bool(self.expected)


def assess(
    evidence: Sequence[LearningEvidence],
    expected_subskills: Sequence[str] = (),
    previously_expected: Sequence[str] = (),
) -> CoverageReport:
    """How much of the topic's named structure the evidence reaches.

    `previously_expected` is what the course map listed when the last snapshot
    was taken. Passing it is how scope expansion is detected: if new material
    added LEFT JOIN to a topic that was only INNER JOIN, the student's evidence
    has not changed but what it has to cover has, and the estimate should say
    so rather than quietly continuing to look complete.
    """
    expected = tuple(dict.fromkeys(s for s in expected_subskills if s))
    evidenced = tuple(
        dict.fromkeys(item.subskill for item in evidence if item.subskill)
    )

    if not expected:
        # No declared structure. The topic is one unit and coverage is whatever
        # the evidence volume says, judged elsewhere.
        return CoverageReport(evidenced=evidenced, ratio=1.0)

    covered = [name for name in expected if name in set(evidenced)]
    uncovered = tuple(name for name in expected if name not in set(evidenced))
    ratio = len(covered) / len(expected)

    previous = {s for s in previously_expected if s}
    expanded = bool(previous) and bool(set(expected) - previous)

    return CoverageReport(
        expected=expected,
        evidenced=evidenced,
        uncovered=uncovered,
        ratio=round(ratio, 6),
        has_gaps=bool(uncovered),
        scope_expanded=expanded,
    )


def per_subskill(
    evidence: Sequence[LearningEvidence],
    expected_subskills: Sequence[str],
    scorer,
    policy: MasteryPolicy,
) -> list[SubskillMastery]:
    """Estimate each named part of a topic on its own evidence.

    `scorer` is the same function used for the topic as a whole, applied to a
    slice. Running one calculation over subsets rather than a second, simpler
    one keeps a subskill and its parent topic from ever disagreeing about what
    the same evidence means.

    A subskill with no evidence is reported as `NOT_ENOUGH_EVIDENCE` rather than
    omitted. The gap is the finding.
    """
    by_name: dict[str, list[LearningEvidence]] = {
        name: [] for name in expected_subskills if name
    }
    for item in evidence:
        if item.subskill and item.subskill in by_name:
            by_name[item.subskill].append(item)

    results: list[SubskillMastery] = []
    for name, slice_ in by_name.items():
        if not slice_:
            results.append(SubskillMastery(name=name))
            continue

        state, score, confidence, weight = scorer(slice_)
        results.append(
            SubskillMastery(
                name=name,
                state=state,
                score=score,
                confidence=confidence,
                evidence_count=len(slice_),
                effective_weight=round(weight, 6),
            )
        )
    return results


def weakest(subskills: Sequence[SubskillMastery]) -> list[str]:
    """Named parts where the evidence is poor - not merely absent.

    Absence and weakness need different responses: one wants assessment, the
    other wants teaching. Conflating them sends a student back through material
    they may already know.
    """
    return [
        item.name
        for item in subskills
        if item.state in {MasteryState.EMERGING, MasteryState.DEVELOPING}
        and item.evidence_count > 0
    ]


def strongest(subskills: Sequence[SubskillMastery]) -> list[str]:
    return [
        item.name
        for item in subskills
        if item.state in {MasteryState.SECURE, MasteryState.STRONG}
    ]


def unevidenced(subskills: Sequence[SubskillMastery]) -> list[str]:
    return [item.name for item in subskills if item.evidence_count == 0]


def caps_state(
    report: CoverageReport, proposed: MasteryState, policy: MasteryPolicy
) -> MasteryState:
    """Hold a state down when the evidence does not span the topic.

    This is the rule that stops extensive evidence on one corner from carrying
    a whole topic. A student who has answered twelve INNER JOIN questions and
    never seen a LEFT JOIN question has demonstrated a great deal about INNER
    JOIN and nothing about SQL Joins as a whole.
    """
    if not report.is_structured:
        return proposed

    gates = policy.gates
    if (
        proposed is MasteryState.STRONG
        and report.ratio < gates.strong_minimum_subskill_coverage
    ):
        proposed = MasteryState.SECURE
    if (
        proposed is MasteryState.SECURE
        and report.ratio < gates.secure_minimum_subskill_coverage
    ):
        proposed = MasteryState.DEVELOPING
    return proposed


def caps_confidence(
    report: CoverageReport, proposed: Confidence, policy: MasteryPolicy
) -> Confidence:
    """Reduce confidence when the topic grew or the evidence has holes.

    Scope expansion is the subtle one. The student did nothing wrong and their
    understanding did not change; the topic did. Saying so through confidence
    rather than through the state is the honest way to put it - what is known is
    still known, and there is now more that is not.
    """
    cap = policy.confidence.scope_expansion_confidence_cap

    if report.scope_expanded and proposed.rank > cap.rank:
        return cap
    if (
        report.is_structured
        and report.ratio < policy.gates.strong_minimum_subskill_coverage
        and proposed is Confidence.HIGH
    ):
        return Confidence.MEDIUM
    return proposed
