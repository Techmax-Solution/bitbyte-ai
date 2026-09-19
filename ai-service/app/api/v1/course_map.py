"""Course map endpoints."""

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
    """Ask for a course map."""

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
    """Generate a course map proposal from everything indexed for a course."""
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
    """Regenerate and report what changed against the confirmed map."""
    with session_scope() as session:
        proposal = generate_proposal(session, request.course_uuid)
        reconcile(proposal, request.confirmed_map)
        metrics = measure_proposal(proposal)

    return ProposalResponse(proposal=proposal, metrics=metrics.as_dict())
