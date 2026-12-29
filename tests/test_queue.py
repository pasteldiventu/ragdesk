import threading

import pytest
from sqlalchemy import select, text

from app import queue
from app.models import Job, JobStatus

pytestmark = pytest.mark.db


def test_claim_returns_none_on_empty_queue(session):
    assert queue.claim_next(session) is None


def test_claim_marks_job_running(session):
    queue.enqueue(session, "demo", {"n": 1})
    session.commit()

    job = queue.claim_next(session)
    assert job is not None
    assert job.payload == {"n": 1}
    assert job.attempts == 1
    stored = session.get(Job, job.id)
    assert stored.status == JobStatus.RUNNING
    assert queue.claim_next(session) is None


def test_failed_job_is_retried_with_backoff_then_fails(session):
    queue.enqueue(session, "demo", {}, max_attempts=2)
    session.commit()

    job = queue.claim_next(session)
    assert queue.mark_failed(session, job, "boom") is False
    # Backoff: not claimable right away.
    assert queue.claim_next(session) is None
    session.execute(text("UPDATE jobs SET run_after = now() - interval '1 second'"))
    session.commit()

    job = queue.claim_next(session)
    assert job.attempts == 2
    assert queue.mark_failed(session, job, "boom again") is True
    stored = session.scalars(select(Job)).one()
    assert stored.status == JobStatus.FAILED
    assert stored.last_error == "boom again"


def test_stale_running_jobs_are_requeued(session):
    queue.enqueue(session, "demo", {})
    session.commit()
    job = queue.claim_next(session)
    session.execute(text("UPDATE jobs SET locked_at = now() - interval '1 hour'"))
    session.commit()

    assert queue.requeue_stale(session, older_than_seconds=600) == 1
    assert queue.claim_next(session).id == job.id


def test_concurrent_workers_never_claim_the_same_job(session, session_factory):
    for n in range(40):
        queue.enqueue(session, "demo", {"n": n})
    session.commit()

    claimed: list[int] = []
    lock = threading.Lock()

    def worker():
        while True:
            with session_factory() as s:
                job = queue.claim_next(s)
            if job is None:
                return
            with lock:
                claimed.append(job.id)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(claimed) == 40
    assert len(set(claimed)) == 40


def test_skip_locked_does_not_block(session, session_factory):
    queue.enqueue(session, "demo", {"n": 1})
    queue.enqueue(session, "demo", {"n": 2})
    session.commit()

    # Another transaction holds a lock on the first job...
    with session_factory() as holder:
        first = holder.scalars(select(Job).order_by(Job.id).limit(1).with_for_update()).one()
        # ...so a worker skips it and takes the second one instead of waiting.
        with session_factory() as other:
            job = queue.claim_next(other)
        assert job is not None
        assert job.id != first.id
        holder.rollback()
