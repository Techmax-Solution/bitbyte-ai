"""Job submission and status endpoints.

This is the whole surface Laravel needs for asynchronous work: submit, poll,
cancel. Long-running AI work never blocks an HTTP request (PRD 24).
"""

from datetime import datetime, timezone
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import require_internal_auth
from app.core.enums import JobState
from app.core.schemas import JobRequest, JobStatus

router = APIRouter(prefix="/jobs", tags=["jobs"])

# In-memory store for the walking skeleton. Replaced by Redis/Postgres-backed
# persistence in app/jobs once the queue lands.
_JOBS: dict[UUID, JobStatus] = {}


@router.post(
    "",
    response_model=JobStatus,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_internal_auth)],
)
async def submit_job(request: JobRequest) -> JobStatus:
    """Accept work and return a job_uuid immediately.

    202 rather than 201: the job is accepted, not complete. Laravel polls the
    status endpoint or waits for the callback.
    """
    now = datetime.now(timezone.utc)
    job = JobStatus(
        job_uuid=uuid4(),
        job_type=request.job_type,
        state=JobState.QUEUED,
        correlation_id=request.correlation_id,
        created_at=now,
        updated_at=now,
    )
    _JOBS[job.job_uuid] = job
    return job


@router.get(
    "/{job_uuid}",
    response_model=JobStatus,
    dependencies=[Depends(require_internal_auth)],
)
async def get_job(job_uuid: UUID) -> JobStatus:
    job = _JOBS.get(job_uuid)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="job_not_found"
        )
    return job


@router.post(
    "/{job_uuid}/cancel",
    response_model=JobStatus,
    dependencies=[Depends(require_internal_auth)],
)
async def cancel_job(job_uuid: UUID) -> JobStatus:
    job = _JOBS.get(job_uuid)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="job_not_found"
        )
    if job.is_terminal:
        return job
    updated = job.model_copy(
        update={
            "state": JobState.CANCELLED,
            "updated_at": datetime.now(timezone.utc),
        }
    )
    _JOBS[job_uuid] = updated
    return updated
