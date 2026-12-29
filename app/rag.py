"""Retrieval and answer generation."""

import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.embeddings import Embedder
from app.llm import LLM
from app.models import Chunk, Document, DocumentStatus

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions using only the numbered sources "
    "provided. Cite the sources you use with their numbers in square brackets, like [1] or "
    "[2][3]. If the sources do not contain the answer, say that you don't know instead of "
    "guessing. Answer in the same language as the question."
)

NO_CONTEXT_ANSWER = "I couldn't find anything about this in the indexed documents."


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    document_id: uuid.UUID
    document_title: str
    document_source: str | None
    position: int
    content: str
    score: float


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[RetrievedChunk]
    model: str


def retrieve(session: Session, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
    distance = Chunk.embedding.cosine_distance(query_vector).label("distance")
    stmt = (
        select(Chunk, Document.title, Document.source, distance)
        .join(Document, Chunk.document_id == Document.id)
        .where(Document.status == DocumentStatus.READY)
        .order_by(distance)
        .limit(top_k)
    )
    return [
        RetrievedChunk(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            document_title=title,
            document_source=source,
            position=chunk.position,
            content=chunk.content,
            score=round(1.0 - float(dist), 4),
        )
        for chunk, title, source, dist in session.execute(stmt).all()
    ]


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    sources = "\n\n".join(
        f"[{i}] {c.content}\n(from: {c.document_title})" for i, c in enumerate(chunks, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question}\n\nAnswer:"


def answer_question(
    session: Session,
    question: str,
    embedder: Embedder,
    llm: LLM,
    top_k: int,
    min_score: float = 0.0,
) -> Answer:
    chunks = [
        c for c in retrieve(session, embedder.embed_query(question), top_k) if c.score > min_score
    ]
    if not chunks:
        return Answer(NO_CONTEXT_ANSWER, [], llm.model)
    text = llm.generate(SYSTEM_PROMPT, build_prompt(question, chunks))
    return Answer(text, chunks, llm.model)
