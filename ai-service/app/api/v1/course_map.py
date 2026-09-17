"""Course map endpoints.

Internal only: Laravel calls these, the frontend never does.

Everything returned here is a *proposal*. Nothing on these routes confirms
anything, and the service has no endpoint that could: confirming is Laravel's
job, and a student's decision reaches this service only as input to
`/course-map/diff`.

Generation is offered both ways round. `/propose` runs it inline, which suits a
course of a few dozen topics, and the `course_map_generation` job type runs the
same code in the background when a course is large enough that a request should
not wait for it.
"""

from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.deps import require_internal_auth
from app.core.database import session_scope
from app.course_intelligence.diff import reconcile
from app.course_intelligence.proposal import generate_proposal
from app.course_intelligence.schemas import ConfirmedMap, CourseMapProposal
from app.course_intelligence.storage import save_proposal
from app.evaluation.course_map import measure_proposal

router = APIRouter(prefix="/course-map", tags=["course-map"])


class ProposeRequest(BaseModel):
    """Ask for a course map.

    `confirmed_map` is optional and should be sent whenever the student has
    already confirmed one. Without it the service cannot honour their renames or
    exclusions, because it has no way to know about them.
    """

    course_uuid: UUID
    confirmed_map: ConfirmedMap | None = None
    persist: bool = True
    correlation_id: str | None = None


class DiffRequest(BaseModel):
    """Compare a stored proposal against the confirmed map."""

    course_uuid: UUID
    confirmed_map: ConfirmedMap
    correlation_id: str | None = None


class ProposalResponse(BaseModel):
    proposal: CourseMapProposal
    metrics: dict = Field(default_factory=dict)


@router.post("/propose", dependencies=[Depends(require_internal_auth)])
async def propose_course_map(request: ProposeRequest) -> ProposalResponse:
    """Generate a course map proposal from everything indexed for a course.

    A course with nothing indexed yet returns an empty proposal carrying a
    warning rather than an error. Having no material is an ordinary state of a
    new course, not a failure of the request.
    """
    with session_scope() as session:
        proposal = generate_proposal(
            session, request.course_uuid, request.confirmed_map
        )
        if request.persist and proposal.topics:
            save_proposal(session, proposal)
        metrics = measure_proposal(proposal)

    return ProposalResponse(proposal=proposal, metrics=metrics.as_dict())


@router.post("/diff", dependencies=[Depends(require_internal_auth)])
async def diff_course_map(request: DiffRequest) -> ProposalResponse:
    """Regenerate and report what changed against the confirmed map.

    Nothing is persisted. This answers "what should I tell the student has
    changed", and the student's answer to that comes back through Laravel.
    """
    with session_scope() as session:
        proposal = generate_proposal(session, request.course_uuid)
        reconcile(proposal, request.confirmed_map)
        metrics = measure_proposal(proposal)

    return ProposalResponse(proposal=proposal, metrics=metrics.as_dict())
