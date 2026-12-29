"""Turn a stored document into embedded chunks."""

import uuid

from sqlalchemy import delete, update
from sqlalchemy.orm import Session

from app.chunking import split_text
from app.config import Settings
from app.embeddings import Embedder
from app.models import Chunk, Document, DocumentStatus

INGEST_DOCUMENT = "ingest_document"


def ingest_document(
    session: Session, document_id: uuid.UUID, embedder: Embedder, settings: Settings
) -> int:
    document = session.get(Document, document_id)
    if document is None:
        # Deleted before the worker got to it: nothing to do.
        return 0

    document.status = DocumentStatus.PROCESSING
    document.error = None
    session.commit()

    texts = split_text(document.content, settings.chunk_size, settings.chunk_overlap)
    vectors = embedder.embed_documents(texts) if texts else []

    # Re-ingesting replaces the old chunks in the same transaction.
    session.execute(delete(Chunk).where(Chunk.document_id == document_id))
    session.add_all(
        Chunk(document_id=document_id, position=i, content=text, embedding=vector)
        for i, (text, vector) in enumerate(zip(texts, vectors, strict=True))
    )
    document.status = DocumentStatus.READY
    document.chunk_count = len(texts)
    session.commit()
    return len(texts)


def mark_document_failed(session: Session, document_id: uuid.UUID, error: str) -> None:
    session.execute(
        update(Document)
        .where(Document.id == document_id)
        .values(status=DocumentStatus.FAILED, error=error[:4000])
    )
    session.commit()
