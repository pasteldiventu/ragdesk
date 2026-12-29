# ragdesk

[![CI](https://github.com/pasteldiventu/ragdesk/actions/workflows/ci.yml/badge.svg)](https://github.com/pasteldiventu/ragdesk/actions/workflows/ci.yml)

**Ask questions about your documents and get answers with citations, running entirely on your own machine.**

ragdesk is a Retrieval-Augmented Generation (RAG) API built with FastAPI, PostgreSQL + pgvector and local models. Send it text or Markdown files, ask a question, and it answers using only the passages it found, telling you which ones it used. No API keys, no per-question cost, and no document ever leaves your computer.

The demo indexes the [FastAPI documentation](https://fastapi.tiangolo.com/) (MIT licensed), so you can ask things like *"How do I run a task after returning a response?"* and get an answer that points to the right pages.

## Features

- **Document ingestion** from JSON or file upload (`.txt`, `.md`), processed in the background.
- **Semantic search** with pgvector, cosine distance and an HNSW index.
- **Grounded answers** from a local LLM (Ollama), with numbered citations and the source excerpts.
- **A job queue inside PostgreSQL** using `SELECT ... FOR UPDATE SKIP LOCKED`: retries with exponential backoff, recovery of stale jobs, and any number of workers. No Redis or RabbitMQ.
- **Pluggable models** chosen by environment variables, with lightweight fakes for tests and offline development.
- **Tests against a real database**, including the migration and concurrent workers, and CI on GitHub Actions.
- **One command to run** with Docker Compose.

## Architecture

```mermaid
flowchart LR
    client([Client]) -->|POST /documents| api[FastAPI]
    client -->|POST /ask| api
    api -->|document + job, one transaction| pg[(PostgreSQL + pgvector)]
    worker[Worker] -->|claim job: SKIP LOCKED| pg
    worker -->|chunk + embed| emb[sentence-transformers]
    worker -->|store vectors| pg
    api -->|embed question| emb
    api -->|nearest chunks| pg
    api -->|question + sources| llm[Ollama]
```

1. `POST /documents` saves the document **and** its ingestion job in the same transaction, then returns `202 Accepted`. A job can never be lost, and there is never a job for a document that was not saved.
2. A worker claims the job, splits the text into overlapping chunks (paragraph-aware, ~1,000 characters), embeds them and stores the vectors.
3. `POST /ask` embeds the question, retrieves the closest chunks from documents that are `ready`, and asks the LLM to answer only from them, citing `[1]`, `[2]`... If nothing relevant is indexed, it says so without calling the model.

## Quick start

Requirements: Docker with Compose. The first start downloads the embedding model (~470 MB) and the LLM (~2 GB for `llama3.2:3b`).

```bash
git clone https://github.com/pasteldiventu/ragdesk.git
cd ragdesk
docker compose up -d --build
```

Interactive API docs: http://localhost:8000/docs

Index the small sample document and ask about it:

```bash
curl -X POST http://localhost:8000/documents/upload -F file=@data/sample/ragdesk.md

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What happens when ingestion fails?"}'
```

```json
{
  "answer": "The job is retried with exponential backoff; after the last attempt the document is marked as failed and the error is saved on it [1].",
  "sources": [
    {"number": 1, "title": "ragdesk", "position": 1, "score": 0.71, "excerpt": "If ingestion fails, the job is retried..."}
  ],
  "model": "llama3.2:3b"
}
```

Load the FastAPI documentation demo (first 60 pages):

```bash
make demo
```

On a slower machine, use a smaller model: `LLM_MODEL=llama3.2:1b docker compose up -d`.

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/documents` | Add a document (`title`, `content`, optional `source`). Returns `202` and queues ingestion. |
| `POST` | `/documents/upload` | Upload a `.txt` or `.md` file (multipart). |
| `GET` | `/documents` | List documents with status (`pending`, `processing`, `ready`, `failed`). |
| `GET` | `/documents/{id}` | One document, with chunk count or error. |
| `DELETE` | `/documents/{id}` | Delete a document and its chunks. |
| `POST` | `/ask` | Ask a question (`question`, optional `top_k`). |
| `GET` | `/health` | API and database status. |

## Configuration

All settings are environment variables; see [`.env.example`](.env.example).

| Variable | Default | Notes |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Multilingual: a question in Portuguese finds English text. |
| `EMBEDDING_DIM` | `384` | Must match the model; changing it needs a migration. |
| `LLM_MODEL` | `llama3.2:3b` | Any model available in Ollama. |
| `EMBEDDING_PROVIDER` | `sentence-transformers` | `hash` runs without downloading a model. |
| `LLM_PROVIDER` | `ollama` | `echo` returns the best source without a model. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters. |
| `TOP_K` | `4` | Chunks sent to the model. |

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # add ",local" for the real embedding model

make test       # unit tests, no database
make test-db    # all tests against PostgreSQL in Docker
make lint
```

Run the API and worker outside Docker with `docker compose up -d db ollama`, then `alembic upgrade head`, `uvicorn app.main:app --reload` and `python -m app.worker`.

## Design decisions

- **PostgreSQL as the queue.** Ingestion volume here is small, and a second piece of infrastructure would add more failure modes than it removes. `SKIP LOCKED` lets several workers poll the same table without blocking each other, and enqueueing in the same transaction as the write gives the guarantees of the transactional outbox pattern for free.
- **Local models.** Privacy and zero running cost matter more for this use case than the extra quality of a hosted model. Both clients sit behind small interfaces, so a hosted provider can be added later without touching the rest of the code.
- **Synchronous SQLAlchemy.** Embedding and generation are CPU-bound and dominate request time, so async database access would add complexity without making answers faster.

## Roadmap

- [ ] PDF ingestion
- [ ] Evaluation set with retrieval hit rate and answer faithfulness
- [ ] Streaming answers
- [ ] Hybrid search (full-text + vector)
- [ ] Simple web UI for the demo

## License

[MIT](LICENSE). The demo content is the FastAPI documentation, © Sebastián Ramírez, also MIT licensed.
