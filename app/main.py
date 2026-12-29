from fastapi import FastAPI

from app.api import ask, documents, health

app = FastAPI(
    title="ragdesk",
    version="0.1.0",
    description=(
        "Ask questions about your documents and get answers with citations. "
        "Runs fully local: PostgreSQL + pgvector for search, a local embedding model "
        "and Ollama for generation."
    ),
)

app.include_router(health.router)
app.include_router(documents.router)
app.include_router(ask.router)
