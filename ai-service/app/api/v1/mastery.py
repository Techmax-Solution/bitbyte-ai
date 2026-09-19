"""Mastery endpoints.

Internal only: Laravel calls these, the frontend never does.

Every route is a pure function of its request. Evidence arrives in the call and
the snapshot leaves in the response; nothing is stored here, because the
evidence records and the persisted snapshots are Laravel's and a second copy
would be a second truth.

Two things about this surface are load-bearing.

**Evidence is passed whole, not incrementally.** `/topics/recalculate` wants
every event for the topic, not just the new ones. That looks wasteful and is
the only way the answer stays stable: recency weighting means yesterday's
evidence is worth something different today, so folding in one new answer
without revisiting the rest would make a student's estimate depend on how their
queue happened to drain.

**Nothing here plans anything.** The adaptation signals say what kind of work
the evidence suggests. Phase 4 owns the student's time and decides whether
there is room for it. There is deliberately no endpoint that could produce a
mission.
"""

from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.deps import require_internal_auth
from app.mastery import transitions
from app.mastery.policy import get_policy
from app.mastery.schemas import (
    MASTERY_POLICY_VERSION,
    AdaptationSignal,
    CourseMasterySummary,
    MasteryChangeEvent,
    MasteryExplanation,
    TopicMasterySnapshot,
)
from app.mastery.service import (
    RecalculationResult,
    TopicContext,
    course_summary,
    rebuild,
    recalculate,
)
from app.tutor.schemas import EvidenceEventProposal

router = APIRouter(prefix="/mastery", tags=["mastery"])


class RecalculateRequest(BaseModel):
    """Recompute one topic from the evidence Laravel holds for it."""

    student_uuid: UUID
    context: TopicContext
    # Every event for this topic. See the module docstring for why.
    events: list[EvidenceEventProposal] = Field(default_factory=list)
    # Current estimates for this topic's prerequisites, when Laravel has them.
    # Without them no prerequisite signal can be produced, which is a missing
    # recommendation rather than a wrong one.
    prerequisite_snapshots: dict[UUID, TopicMasterySnapshot] = Field(
        default_factory=dict
    )
    correlation_id: str | None = None


class RebuildRequest(BaseModel):
    """Recompute a set of topics from evidence history.

    The safe path after an algorithm change, a bug fix or a question
    invalidation. Restricted to internal callers: this is an administrative
    operation, not something a student triggers.
    """

    student_uuid: UUID
    contexts: list[TopicContext] = Field(default_factory=list)
    events_by_topic: dict[UUID, list[EvidenceEventProposal]] = Field(
        default_factory=dict
    )
    correlation_id: str | None = None


class RebuildResponse(BaseModel):
    results: list[RecalculationResult] = Field(default_factory=list)
    changed_count: int = 0
    replan_recommended: bool = False


class CourseSummaryRequest(BaseModel):
    course_uuid: UUID
    course_title: str = ""
    snapshots: list[TopicMasterySnapshot] = Field(default_factory=list)


class ExplainRequest(BaseModel):
    snapshot: TopicMasterySnapshot
    previous_snapshot: TopicMasterySnapshot | None = None


class SignalsRequest(BaseModel):
    snapshots: list[TopicMasterySnapshot] = Field(default_factory=list)
    changes: list[MasteryChangeEvent] = Field(default_factory=list)


class SignalsResponse(BaseModel):
    signals: list[AdaptationSignal] = Field(default_factory=list)
    planner_feedback: list[dict] = Field(default_factory=list)
    replan_recommended: bool = False


@router.post("/topics/recalculate", dependencies=[Depends(require_internal_auth)])
async def recalculate_topic(request: RecalculateRequest) -> RecalculationResult:
    """Recompute one topic's mastery.

    Returns the snapshot, what changed, why, and what the evidence suggests
    should happen next. A topic with no valid evidence comes back as
    `not_enough_evidence` with no score - which is a real state of somebody's
    course and not a failure.
    """
    return recalculate(
        request.events,
        request.context,
        request.student_uuid,
        prerequisites=request.prerequisite_snapshots,
    )


@router.post("/rebuild", dependencies=[Depends(require_internal_auth)])
async def rebuild_mastery(request: RebuildRequest) -> RebuildResponse:
    """Recompute several topics from evidence history.

    Produces the same snapshots an incremental update would, which is what
    makes it usable as a check on the incremental path as well as a repair for
    it.
    """
    results = rebuild(
        request.events_by_topic,
        request.contexts,
        request.student_uuid,
    )
    return RebuildResponse(
        results=results,
        changed_count=sum(1 for result in results if result.change is not None),
        replan_recommended=any(result.replan_recommended for result in results),
    )


@router.post("/courses/summary", dependencies=[Depends(require_internal_auth)])
async def summarise_course(request: CourseSummaryRequest) -> CourseMasterySummary:
    """How a course stands, as counts of topics by state.

    Deliberately not a single percentage. Averaging topic scores would let two
    well-known topics hide four nobody has been asked about, and the result
    would read as a grade.
    """
    return course_summary(
        request.snapshots, request.course_uuid, request.course_title
    )


@router.post("/topics/explain", dependencies=[Depends(require_internal_auth)])
async def explain_mastery(request: ExplainRequest) -> MasteryExplanation:
    """Why an estimate is what it is, in words a student can read.

    Assembled from the snapshot's reason codes, which were produced by
    deterministic checks over the evidence. Nothing is generated: the words and
    the arithmetic cannot disagree because the words are built from it.
    """
    return transitions.explain(request.snapshot, request.previous_snapshot)


@router.post("/signals", dependencies=[Depends(require_internal_auth)])
async def adaptation_signals(request: SignalsRequest) -> SignalsResponse:
    """What the evidence across several topics suggests.

    Recommendations about kinds of work, with an urgency so a planner choosing
    between them under a fixed budget has something to sort by. The choice
    remains Phase 4's.
    """
    from app.mastery import adaptation

    collected: list[AdaptationSignal] = []
    feedback: list[dict] = []

    for snapshot in request.snapshots:
        signals = adaptation.for_topic(snapshot)
        collected.extend(signals)
        feedback.append(adaptation.planner_feedback(snapshot, signals))

    return SignalsResponse(
        signals=collected,
        planner_feedback=feedback,
        replan_recommended=adaptation.should_replan(request.changes),
    )


@router.get("/policy", dependencies=[Depends(require_internal_auth)])
async def policy() -> dict:
    """The mastery rules and versions in force.

    Returned so an estimate recorded last term stays explainable: "why was I
    Secure in March" has to be answerable against the rules that were in force
    in March, not the ones in force when the question is asked.
    """
    active = get_policy()
    return {
        "mastery_policy_version": MASTERY_POLICY_VERSION,
        "weight_config_version": active.weight_config_version,
        "recency_policy_version": active.recency_policy_version,
        "confidence_policy_version": active.confidence_policy_version,
        "states": [
            "not_enough_evidence",
            "emerging",
            "developing",
            "secure",
            "strong",
        ],
        "thresholds": {
            "emerging_enter": active.thresholds.emerging_enter,
            "developing_enter": active.thresholds.developing_enter,
            "secure_enter": active.thresholds.secure_enter,
            "strong_enter": active.thresholds.strong_enter,
            "emerging_stay": active.thresholds.emerging_stay,
            "developing_stay": active.thresholds.developing_stay,
            "secure_stay": active.thresholds.secure_stay,
            "strong_stay": active.thresholds.strong_stay,
        },
        "minimum_evidence_weight": active.gates.minimum_evidence_weight,
        "minimum_evidence_events": active.gates.minimum_evidence_events,
        "recency_half_life_days": active.recency.half_life_days,
        "minimum_recency_factor": active.recency.minimum_recency_factor,
        "strong_requires_application": active.gates.strong_requires_application,
        "strong_requires_delayed_retrieval": (
            active.gates.strong_requires_delayed_retrieval
        ),
        "material_score_delta": active.change.material_score_delta,
    }
