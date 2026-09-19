"""Tutor quality metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from app.tutor.concepts import stems
from app.tutor.evidence import TopicEvidence
from app.tutor.schemas import (
    ContentProvenance,
    CorrectnessState,
    EvidenceEventProposal,
    EvidenceStrength,
    HintLevel,
    LearningSessionPlan,
    LessonStepContent,
    SessionCompletion,
)

logger = structlog.get_logger(__name__)

# Counting it as unsupported would fire the metric on every step.
_FRAMING = stems(
    "by the end of this step you should be able to now your turn an example "
    "from your materials so far that covers the aim was references are listed "
    "with each step before we start on a quick check laid out the same thing "
    "says written version below rule practise constructed for does not appear "
    "which builds what already know about this area and your materials give "
    "but no second one built from that to on it is page pages slide slides "
    "section above everything source sources state states itself through work "
    "worked of"
)


@dataclass
class TutorMetrics:
    """Measurements over one session."""

    steps_generated: int = 0
    steps_with_citations: int = 0
    steps_unsupported: int = 0
    steps_truncated: int = 0
    citation_failures: int = 0
    supplementary_steps: int = 0
    generated_examples: int = 0

    total_step_words: int = 0
    interactions_offered: int = 0
    interactions_unavailable: int = 0

    responses: int = 0
    correct: int = 0
    partially_correct: int = 0
    incorrect: int = 0
    unclear: int = 0
    independent_successes: int = 0
    hints_used: int = 0
    misconceptions_observed: int = 0

    evidence_events: int = 0
    no_strength_events: int = 0

    insufficient_evidence: bool = False
    blocked_reason: str = ""
    conflicts_surfaced: int = 0
    low_confidence_sources: int = 0

    planned_minutes: int = 0
    budget_minutes: int = 0

    unsupported_step_types: list[str] = field(default_factory=list)

    @property
    def unsupported_claim_rate(self) -> float:
        """Steps teaching vocabulary no cited source contains."""
        if not self.steps_generated:
            return 0.0
        return round(self.steps_unsupported / self.steps_generated, 4)

    @property
    def citation_failure_rate(self) -> float:
        if not self.steps_generated:
            return 0.0
        return round(self.citation_failures / self.steps_generated, 4)

    @property
    def average_step_words(self) -> float:
        """Concision, measured rather than assumed."""
        if not self.steps_generated:
            return 0.0
        return round(self.total_step_words / self.steps_generated, 1)

    @property
    def hints_per_interaction(self) -> float:
        if not self.responses:
            return 0.0
        return round(self.hints_used / self.responses, 2)

    @property
    def independence_rate(self) -> float:
        """Correct answers reached without help."""
        if not self.correct:
            return 0.0
        return round(self.independent_successes / self.correct, 2)

    @property
    def fits_budget(self) -> bool:
        return self.planned_minutes <= self.budget_minutes or not self.budget_minutes

    def as_dict(self) -> dict:
        return {
            "steps_generated": self.steps_generated,
            "steps_with_citations": self.steps_with_citations,
            "unsupported_claim_rate": self.unsupported_claim_rate,
            "citation_failure_rate": self.citation_failure_rate,
            "average_step_words": self.average_step_words,
            "steps_truncated": self.steps_truncated,
            "supplementary_steps": self.supplementary_steps,
            "generated_examples": self.generated_examples,
            "interactions_offered": self.interactions_offered,
            "interactions_unavailable": self.interactions_unavailable,
            "responses": self.responses,
            "correct": self.correct,
            "partially_correct": self.partially_correct,
            "incorrect": self.incorrect,
            "unclear": self.unclear,
            "independent_successes": self.independent_successes,
            "independence_rate": self.independence_rate,
            "hints_per_interaction": self.hints_per_interaction,
            "misconceptions_observed": self.misconceptions_observed,
            "evidence_events": self.evidence_events,
            "no_strength_events": self.no_strength_events,
            "insufficient_evidence": self.insufficient_evidence,
            "blocked_reason": self.blocked_reason,
            "conflicts_surfaced": self.conflicts_surfaced,
            "low_confidence_sources": self.low_confidence_sources,
            "planned_minutes": self.planned_minutes,
            "budget_minutes": self.budget_minutes,
            "fits_budget": self.fits_budget,
            "unsupported_step_types": self.unsupported_step_types,
        }


def _teaches_unsupported_vocabulary(
    content: LessonStepContent,
    evidence: TopicEvidence,
    topic_title: str,
    objective: str = "",
) -> bool:
    """Whether a step uses topical words no source of its own contains."""
    cited = {c.chunk_uuid for c in content.citations}
    pool = [r for r in evidence.results if r.chunk_uuid in cited] or evidence.supporting

    vocabulary: set[str] = set()
    for source in pool:
        vocabulary |= stems(source.text)

    allowed = vocabulary | _FRAMING | stems(topic_title) | stems(objective)
    introduced = {
        term for term in stems(content.body) if term.isalpha() and term not in allowed
    }
    return bool(introduced)


def measure_session(
    plan: LearningSessionPlan | None,
    contents: list[LessonStepContent],
    evidence: TopicEvidence,
    topic_title: str,
    events: list[EvidenceEventProposal] | None = None,
    completion: SessionCompletion | None = None,
    budget_minutes: int = 0,
    blocked_reason: str = "",
) -> TutorMetrics:
    """Measure one session's output."""
    metrics = TutorMetrics(
        budget_minutes=budget_minutes,
        insufficient_evidence=plan is None,
        blocked_reason=blocked_reason,
        conflicts_surfaced=len(evidence.assessment.conflicting),
        low_confidence_sources=len(evidence.skipped_low_confidence)
        + sum(1 for r in evidence.supporting if r.is_low_confidence),
    )
    if plan is not None:
        metrics.planned_minutes = plan.planned_minutes

    for content in contents:
        metrics.steps_generated += 1
        metrics.total_step_words += content.word_count

        if content.citations:
            metrics.steps_with_citations += 1
        if content.is_supplementary:
            metrics.supplementary_steps += 1
        elif _teaches_unsupported_vocabulary(
            content,
            evidence,
            topic_title,
            plan.learning_objective if plan else "",
        ):
            metrics.steps_unsupported += 1
            metrics.unsupported_step_types.append(content.step_type.value)

        if content.provenance is ContentProvenance.AI_GENERATED_EXAMPLE:
            metrics.generated_examples += 1
        if "citation_validation_failed" in content.validation_warnings:
            metrics.citation_failures += 1
        if "step_truncated_to_word_limit" in content.validation_warnings:
            metrics.steps_truncated += 1
        if "interaction_unavailable_for_sources" in content.validation_warnings:
            metrics.interactions_unavailable += 1
        if content.interaction is not None:
            metrics.interactions_offered += 1

    for event in events or []:
        metrics.evidence_events += 1
        if event.strength is EvidenceStrength.NONE:
            metrics.no_strength_events += 1
        if event.correctness is None:
            continue
        metrics.responses += 1
        metrics.hints_used += int(event.hint_level)
        if event.misconception_codes:
            metrics.misconceptions_observed += 1
        if event.correctness is CorrectnessState.CORRECT:
            metrics.correct += 1
            if event.independent:
                metrics.independent_successes += 1
        elif event.correctness is CorrectnessState.PARTIALLY_CORRECT:
            metrics.partially_correct += 1
        elif event.correctness is CorrectnessState.INCORRECT:
            metrics.incorrect += 1
        elif event.correctness is CorrectnessState.UNCLEAR:
            metrics.unclear += 1

    if completion is not None:
        metrics.hints_used = max(metrics.hints_used, completion.hints_used)

    logger.info(
        "tutor.session_measured",
        session_uuid=str(plan.session_uuid) if plan else None,
        **{
            key: value
            for key, value in metrics.as_dict().items()
            if key != "unsupported_step_types"
        },
    )
    return metrics


def aggregate(runs: list[TutorMetrics]) -> dict:
    """Roll several sessions into the numbers worth watching over time."""
    if not runs:
        return {}

    return {
        "sessions": len(runs),
        "blocked_sessions": sum(1 for r in runs if r.insufficient_evidence),
        "insufficient_evidence_rate": round(
            sum(1 for r in runs if r.insufficient_evidence) / len(runs), 4
        ),
        "supplementary_rate": round(
            sum(1 for r in runs if r.supplementary_steps) / len(runs), 4
        ),
        "mean_unsupported_claim_rate": round(
            sum(r.unsupported_claim_rate for r in runs) / len(runs), 4
        ),
        "worst_unsupported_claim_rate": max(r.unsupported_claim_rate for r in runs),
        "mean_citation_failure_rate": round(
            sum(r.citation_failure_rate for r in runs) / len(runs), 4
        ),
        "worst_citation_failure_rate": max(r.citation_failure_rate for r in runs),
        "mean_step_words": round(
            sum(r.average_step_words for r in runs) / len(runs), 1
        ),
        "mean_steps_per_session": round(
            sum(r.steps_generated for r in runs) / len(runs), 1
        ),
        "mean_hints_per_interaction": round(
            sum(r.hints_per_interaction for r in runs) / len(runs), 2
        ),
        "sessions_over_budget": sum(1 for r in runs if not r.fits_budget),
        "conflicts_surfaced": sum(r.conflicts_surfaced for r in runs),
        "misconceptions_observed": sum(r.misconceptions_observed for r in runs),
    }


def hint_ladder_is_monotonic(levels: list[HintLevel]) -> bool:
    """Whether help only ever increased."""
    return levels == sorted(levels)
