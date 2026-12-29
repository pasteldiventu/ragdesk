"""Background worker: `python -m app.worker`.

Run as many copies as you like; SKIP LOCKED keeps them from picking the same job.
"""

import logging
import signal
import time
import uuid

from sqlalchemy.orm import Session, sessionmaker

from app import queue
from app.config import Settings, get_settings
from app.db import get_session_factory
from app.embeddings import Embedder, get_embedder
from app.ingestion import INGEST_DOCUMENT, ingest_document, mark_document_failed

log = logging.getLogger("ragdesk.worker")


def process_one(
    session_factory: sessionmaker[Session], embedder: Embedder, settings: Settings
) -> bool:
    """Claim and run one job. Returns False when there was nothing to do."""
    with session_factory() as session:
        job = queue.claim_next(session)
    if job is None:
        return False

    log.info("job %s (%s) attempt %s/%s", job.id, job.kind, job.attempts, job.max_attempts)
    try:
        with session_factory() as session:
            if job.kind == INGEST_DOCUMENT:
                count = ingest_document(
                    session, uuid.UUID(job.payload["document_id"]), embedder, settings
                )
                log.info("document %s: %s chunks", job.payload["document_id"], count)
            else:
                raise ValueError(f"unknown job kind: {job.kind}")
        with session_factory() as session:
            queue.mark_done(session, job.id)
    except Exception as exc:  # noqa: BLE001 - any failure is recorded on the job
        log.exception("job %s failed", job.id)
        error = f"{type(exc).__name__}: {exc}"
        with session_factory() as session:
            final = queue.mark_failed(session, job, error)
            if final and job.kind == INGEST_DOCUMENT:
                mark_document_failed(session, uuid.UUID(job.payload["document_id"]), error)
    return True


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    session_factory = get_session_factory()
    embedder = get_embedder()

    stopping = False

    def stop(*_: object) -> None:
        nonlocal stopping
        stopping = True
        log.info("stopping after the current job")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    log.info("worker started")
    last_sweep = 0.0
    while not stopping:
        if time.monotonic() - last_sweep > 60:
            with session_factory() as session:
                requeued = queue.requeue_stale(session, settings.job_stale_after_seconds)
            if requeued:
                log.warning("requeued %s stale jobs", requeued)
            last_sweep = time.monotonic()
        if not process_one(session_factory, embedder, settings):
            time.sleep(settings.worker_poll_seconds)


if __name__ == "__main__":
    run()
