"""How much of a topic the evidence actually reaches."""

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
    """Which parts of a topic the evidence touches."""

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
    """How much of the topic's named structure the evidence reaches."""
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
    """Estimate each named part of a topic on its own evidence."""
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
    """Named parts where the evidence is poor - not merely absent."""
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
    """Hold a state down when the evidence does not span the topic."""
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
    """Reduce confidence when the topic grew or the evidence has holes."""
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
