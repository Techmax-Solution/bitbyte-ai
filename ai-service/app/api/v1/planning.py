"""Planning endpoints.

Internal only: Laravel calls these, the frontend never does.

Everything here is a proposal. The service holds no canonical planning state —
availability, missions, completions and reschedules all belong to Laravel, and
the whole snapshot arrives in the request. That keeps one planner working from
one set of facts rather than two copies that drift.

`/plan` is the main operation and returns all three planning levels at once:
roadmaps per course, how the week divides, and today's mission. `/mission`
answers the narrower question when only today is wanted, and `/explain` exists
so a student tapping "why this?" gets the actual factors rather than a
regenerated justification.
"""

from datetime import date
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.deps import require_internal_auth
from app.planning.activities import generate_candidates
from app.planning.capacity import local_today
from app.planning.diff import diff_plans
from app.planning.explain import explain_activity
from app.planning.mission import compose
from app.planning.plan import build_plan
from app.planning.policy import get_policy
from app.planning.recovery import recover, remaining_after_partial
from app.planning.schemas import (
    Mission,
    PlanChange,
    PlannedActivity,
    PlanningSnapshot,
    StudentPlan,
)

router = APIRouter(prefix="/planning", tags=["planning"])


class PlanRequest(BaseModel):
    """Ask for a full plan.

    `snapshot` carries everything Laravel owns. Sending it each time is
    deliberate: a planner working from its own stale mirror of someone's
    timetable produces confident plans for a week that no longer exists.
    """

    snapshot: PlanningSnapshot
    correlation_id: str | None = None


class MissionRequest(BaseModel):
    snapshot: PlanningSnapshot
    for_date: date | None = None
    correlation_id: str | None = None


class RecoveryRequest(BaseModel):
    """Work out what carries forward from a session that did not finish."""

    snapshot: PlanningSnapshot
    mission: Mission
    completed_activity_uuids: list[UUID] = Field(default_factory=list)
    next_date: date
    correlation_id: str | None = None


class DiffRequest(BaseModel):
    previous: StudentPlan
    current: StudentPlan
    correlation_id: str | None = None


class ExplainRequest(BaseModel):
    activity: PlannedActivity


class PlanResponse(BaseModel):
    plan: StudentPlan


class MissionResponse(BaseModel):
    mission: Mission


class RecoveryResponse(BaseModel):
    carried_forward: list[PlannedActivity]
    deferred: list[PlannedActivity]
    dropped: list[PlannedActivity]
    summary: str


class DiffResponse(BaseModel):
    changes: list[PlanChange]


class ExplainResponse(BaseModel):
    """Product-level decision factors.

    Reason codes and the contexts behind them. Never internal scores or
    weights: those are how the decision was reached, and only what it was
    reached from is the student's business.
    """

    summary: str
    reason_codes: list[str]
    expected_effect: str


@router.post("/plan", dependencies=[Depends(require_internal_auth)])
async def plan_student(request: PlanRequest) -> PlanResponse:
    """Roadmaps, weekly allocation and today's mission, in one call.

    A student with no stated availability gets a plan carrying
    `availability_required` rather than an error. Not having answered that
    question yet is an ordinary state, and inventing capacity to paper over it
    would mean inventing homework.
    """
    return PlanResponse(plan=build_plan(request.snapshot))


@router.post("/mission", dependencies=[Depends(require_internal_auth)])
async def todays_mission(request: MissionRequest) -> MissionResponse:
    """Just today, for when the full plan is not needed."""
    snapshot = request.snapshot
    for_date = request.for_date or snapshot.for_date or local_today(snapshot.timezone)
    candidates = generate_candidates(snapshot, for_date)
    return MissionResponse(mission=compose(snapshot, candidates, for_date))


@router.post("/recover", dependencies=[Depends(require_internal_auth)])
async def recover_session(request: RecoveryRequest) -> RecoveryResponse:
    """What survives a missed or half-finished session.

    Completed activities stay completed, and nothing accumulates: only what
    fits the next session carries forward, and the rest is reported as deferred
    rather than stacked into a day nobody could work through.
    """
    unfinished = remaining_after_partial(
        request.mission, set(request.completed_activity_uuids)
    )
    outcome = recover(request.snapshot, unfinished, request.next_date)

    return RecoveryResponse(
        carried_forward=outcome.still_relevant,
        deferred=outcome.deferred,
        dropped=outcome.dropped,
        summary=outcome.summary,
    )


@router.post("/diff", dependencies=[Depends(require_internal_auth)])
async def diff_student_plans(request: DiffRequest) -> DiffResponse:
    """What changed between two plans, and why."""
    return DiffResponse(changes=diff_plans(request.previous, request.current))


@router.post("/explain", dependencies=[Depends(require_internal_auth)])
async def explain_choice(request: ExplainRequest) -> ExplainResponse:
    """Why this activity was chosen."""
    activity = request.activity
    return ExplainResponse(
        summary=activity.reason_summary or explain_activity(activity),
        reason_codes=[code.value for code in activity.reason_codes],
        expected_effect=activity.expected_effect,
    )


@router.get("/policy", dependencies=[Depends(require_internal_auth)])
async def current_policy() -> dict:
    """The policy in force, so a plan stays explainable after weights change."""
    policy = get_policy()
    return {
        "policy_version": policy.version,
        "buffer_fraction": policy.capacity.buffer_fraction,
        "maximum_activities": policy.mission.maximum_activities,
        "maximum_courses": policy.mission.maximum_courses,
        "maximum_course_share": policy.mission.maximum_course_share,
    }
