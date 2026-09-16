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
from app.jobs.dependencies import get_job_store
from app.jobs.store import JobStore

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post(
    "",
    response_model=JobStatus,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_internal_auth)],
)
async def submit_job(
    request: JobRequest, store: JobStore = Depends(get_job_store)
) -> JobStatus:
    """Accept work and return a job_uuid immediately.

    202 rather than 201: the job is accepted, not complete. Laravel polls the
    status endpoint or waits for the callback.
    """
    now = datetime.now(timezone.utc)
    job = JobStatus(
        job_uuid=uuid4(),
        job_type=request.job_type,
        state=JobState.QUEUED,
        course_uuid=request.course_uuid,
        correlation_id=request.correlation_id,
        payload=request.payload,
        created_at=now,
        updated_at=now,
    )
    store.enqueue(job)
    return job


@router.get(
    "/{job_uuid}",
    response_model=JobStatus,
    dependencies=[Depends(require_internal_auth)],
)
async def get_job(
    job_uuid: UUID, store: JobStore = Depends(get_job_store)
) -> JobStatus:
    job = store.get(job_uuid)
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
async def cancel_job(
    job_uuid: UUID, store: JobStore = Depends(get_job_store)
) -> JobStatus:
    """Cancel a job. Idempotent: cancelling a terminal job returns it unchanged.

    A cancelled job may still be sitting in the pending queue; the worker skips
    any claimed job that is no longer QUEUED rather than running it.
    """
    job = store.get(job_uuid)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="job_not_found"
        )
    if job.is_terminal:
        return job
    cancelled = job.model_copy(
        update={
            "state": JobState.CANCELLED,
            "updated_at": datetime.now(timezone.utc),
        }
    )
    store.save(cancelled)
    return cancelled
