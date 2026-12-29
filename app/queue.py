"""A small job queue on top of PostgreSQL.

Workers claim jobs with `SELECT ... FOR UPDATE SKIP LOCKED`, so several workers can poll the
same table without ever picking the same job and without blocking each other. Enqueueing happens
in the caller's transaction, so a document and its ingestion job are committed together or not
at all (no lost jobs, no jobs for documents that do not exist).
"""

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.models import Job, JobStatus


@dataclass(frozen=True)
class ClaimedJob:
    id: int
    kind: str
    payload: dict[str, Any]
    attempts: int
    max_attempts: int


def enqueue(session: Session, kind: str, payload: dict[str, Any], max_attempts: int = 3) -> Job:
    """Add a job to the session. The caller commits."""
    job = Job(kind=kind, payload=payload, max_attempts=max_attempts)
    session.add(job)
    return job


def claim_next(session: Session) -> ClaimedJob | None:
    """Claim the oldest ready job, or return None when the queue is empty."""
    stmt = (
        select(Job)
        .where(Job.status == JobStatus.QUEUED, Job.run_after <= func.now())
        .order_by(Job.run_after, Job.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    job = session.scalars(stmt).first()
    if job is None:
        session.rollback()
        return None
    job.status = JobStatus.RUNNING
    job.attempts += 1
    job.locked_at = func.now()
    session.commit()
    return ClaimedJob(job.id, job.kind, dict(job.payload), job.attempts, job.max_attempts)


def mark_done(session: Session, job_id: int) -> None:
    session.execute(
        update(Job)
        .where(Job.id == job_id)
        .values(status=JobStatus.DONE, locked_at=None, last_error=None)
    )
    session.commit()


def backoff_seconds(attempts: int) -> int:
    """Exponential backoff: 2, 4, 8, ... seconds, capped at 5 minutes."""
    return min(2**attempts, 300)


def mark_failed(session: Session, job: ClaimedJob, error: str) -> bool:
    """Record a failure. Returns True when the job will not be retried again."""
    final = job.attempts >= job.max_attempts
    values: dict[str, Any] = {"locked_at": None, "last_error": error[:4000]}
    if final:
        values["status"] = JobStatus.FAILED
    else:
        values["status"] = JobStatus.QUEUED
        values["run_after"] = func.now() + timedelta(seconds=backoff_seconds(job.attempts))
    session.execute(update(Job).where(Job.id == job.id).values(**values))
    session.commit()
    return final


def requeue_stale(session: Session, older_than_seconds: int) -> int:
    """Put back jobs whose worker died mid-run. Returns how many were requeued."""
    result = session.execute(
        update(Job)
        .where(
            Job.status == JobStatus.RUNNING,
            Job.locked_at < func.now() - timedelta(seconds=older_than_seconds),
        )
        .values(status=JobStatus.QUEUED, locked_at=None)
    )
    session.commit()
    return result.rowcount or 0
