from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_session
from app.embeddings import Embedder, get_embedder
from app.llm import LLM, LLMError, get_llm
from app.rag import answer_question
from app.schemas import AskRequest, AskResponse, SourceOut

router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    llm: Annotated[LLM, Depends(get_llm)],
) -> AskResponse:
    """Answer a question from the indexed documents, citing the chunks used."""
    try:
        result = answer_question(
            session, request.question, embedder, llm, request.top_k or settings.top_k
        )
    except LLMError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    return AskResponse(
        answer=result.text,
        model=result.model,
        sources=[
            SourceOut(
                number=i,
                document_id=c.document_id,
                title=c.document_title,
                source=c.document_source,
                position=c.position,
                score=c.score,
                excerpt=c.content[:500],
            )
            for i, c in enumerate(result.sources, start=1)
        ],
    )
