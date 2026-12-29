import uuid
from pathlib import PurePath
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import queue
from app.config import Settings, get_settings
from app.db import get_session
from app.ingestion import INGEST_DOCUMENT
from app.models import Document
from app.schemas import DocumentCreate, DocumentList, DocumentOut

router = APIRouter(prefix="/documents", tags=["documents"])

SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]

ALLOWED_EXTENSIONS = {".txt", ".md", ".markdown"}


def _create(session: Session, settings: Settings, data: DocumentCreate) -> Document:
    document = Document(title=data.title, content=data.content, source=data.source)
    session.add(document)
    session.flush()  # assigns the id
    # Same transaction: the document and its job are saved together.
    queue.enqueue(
        session,
        INGEST_DOCUMENT,
        {"document_id": str(document.id)},
        max_attempts=settings.job_max_attempts,
    )
    session.commit()
    session.refresh(document)
    return document


@router.post("", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
def create_document(data: DocumentCreate, session: SessionDep, settings: SettingsDep) -> Document:
    """Store a text document and queue it for chunking and embedding."""
    return _create(session, settings, data)


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    session: SessionDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description=".txt or .md file, UTF-8")],
    title: Annotated[str | None, Form()] = None,
) -> Document:
    filename = file.filename or "upload.txt"
    if PurePath(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only .txt and .md files are supported for now"
        )
    raw = await file.read(settings.max_upload_bytes + 1)
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "File is too large")
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "File must be UTF-8") from exc
    if not content.strip():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "File is empty")
    data = DocumentCreate(title=title or PurePath(filename).stem, content=content, source=filename)
    return _create(session, settings, data)


@router.get("", response_model=DocumentList)
def list_documents(
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentList:
    total = session.scalar(select(func.count()).select_from(Document)) or 0
    rows = session.scalars(
        select(Document).order_by(Document.created_at.desc()).limit(limit).offset(offset)
    ).all()
    return DocumentList(items=[DocumentOut.model_validate(r) for r in rows], total=total)


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: uuid.UUID, session: SessionDep) -> Document:
    document = session.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return document


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: uuid.UUID, session: SessionDep) -> None:
    document = session.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    session.delete(document)
    session.commit()
