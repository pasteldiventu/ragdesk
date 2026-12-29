import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db import get_session
from app.embeddings import get_embedder
from app.llm import LLMError, get_llm
from app.main import app
from app.models import Job, JobStatus
from app.rag import NO_CONTEXT_ANSWER
from app.worker import process_one

pytestmark = pytest.mark.db


@pytest.fixture
def client(session_factory, embedder, llm):
    def _session():
        with session_factory() as s:
            yield s

    app.dependency_overrides[get_session] = _session
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_llm] = lambda: llm
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def run_worker(session_factory, embedder, settings):
    while process_one(session_factory, embedder, settings):
        pass


DOC = {
    "title": "Path parameters",
    "source": "https://fastapi.tiangolo.com/tutorial/path-params/",
    "content": (
        "You can declare path parameters with the same syntax used by Python format strings.\n\n"
        "The value of the path parameter item_id will be passed to your function as the "
        "argument item_id.\n\n"
        "Background tasks are useful for operations that need to happen after a request, "
        "like sending an email notification."
    ),
}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "database": "ok"}


def test_document_is_queued_then_indexed(client, session_factory, embedder, settings):
    response = client.post("/documents", json=DOC)
    assert response.status_code == 202
    document = response.json()
    assert document["status"] == "pending"

    with session_factory() as s:
        job = s.scalars(select(Job)).one()
        assert job.kind == "ingest_document"
        assert job.payload == {"document_id": document["id"]}

    run_worker(session_factory, embedder, settings)

    indexed = client.get(f"/documents/{document['id']}").json()
    assert indexed["status"] == "ready"
    assert indexed["chunk_count"] >= 1
    with session_factory() as s:
        assert s.scalars(select(Job)).one().status == JobStatus.DONE


def test_ask_returns_answer_with_sources(client, session_factory, embedder, settings):
    doc_id = client.post("/documents", json=DOC).json()["id"]
    run_worker(session_factory, embedder, settings)

    response = client.post("/ask", json={"question": "How do I declare path parameters?"})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "echo"
    assert body["sources"]
    assert body["sources"][0]["document_id"] == doc_id
    assert body["sources"][0]["number"] == 1
    assert "path parameter" in body["answer"].lower()


def test_ask_without_documents_does_not_call_the_model(client):
    response = client.post("/ask", json={"question": "Anything indexed?"})
    assert response.json() == {"answer": NO_CONTEXT_ANSWER, "sources": [], "model": "echo"}


def test_pending_documents_are_not_searched(client):
    client.post("/documents", json=DOC)  # worker not run
    assert client.post("/ask", json={"question": "path parameters"}).json()["sources"] == []


def test_upload_markdown_file(client):
    files = {"file": ("notes.md", b"# Notes\n\nSome text.", "text/markdown")}
    response = client.post("/documents/upload", files=files)
    assert response.status_code == 202
    assert response.json()["title"] == "notes"
    assert response.json()["source"] == "notes.md"


def test_upload_rejects_other_file_types(client):
    files = {"file": ("report.pdf", b"%PDF-1.7", "application/pdf")}
    assert client.post("/documents/upload", files=files).status_code == 415


def test_list_and_delete(client):
    doc_id = client.post("/documents", json=DOC).json()["id"]
    listing = client.get("/documents").json()
    assert listing["total"] == 1
    assert listing["items"][0]["id"] == doc_id

    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get(f"/documents/{doc_id}").status_code == 404


def test_llm_failure_returns_502(client, session_factory, embedder, settings):
    client.post("/documents", json=DOC)
    run_worker(session_factory, embedder, settings)

    class BrokenLLM:
        model = "broken"

        def generate(self, system, prompt):
            raise LLMError("Ollama is not running")

    app.dependency_overrides[get_llm] = lambda: BrokenLLM()
    response = client.post("/ask", json={"question": "path parameters"})
    assert response.status_code == 502
    assert "Ollama" in response.json()["detail"]


def test_ingestion_failure_marks_document_failed(client, session_factory, settings):
    doc_id = client.post("/documents", json=DOC).json()["id"]

    class BrokenEmbedder:
        dim = settings.embedding_dim

        def embed_documents(self, texts):
            raise RuntimeError("model crashed")

        def embed_query(self, text):
            raise RuntimeError("model crashed")

    with session_factory() as s:
        s.execute(Job.__table__.update().values(max_attempts=1))
        s.commit()
    process_one(session_factory, BrokenEmbedder(), settings)

    document = client.get(f"/documents/{doc_id}").json()
    assert document["status"] == "failed"
    assert "model crashed" in document["error"]
