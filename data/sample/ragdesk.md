# About ragdesk

ragdesk is a self-hosted API that answers questions about your documents. Every answer cites the passages it used, so you can check where each claim came from.

## How ingestion works

When you send a document to POST /documents, the API stores it and adds an ingestion job to the jobs table in the same database transaction. A background worker claims the job with SELECT ... FOR UPDATE SKIP LOCKED, splits the text into overlapping chunks of about 1,000 characters, turns each chunk into an embedding vector and saves the vectors in PostgreSQL with the pgvector extension.

If ingestion fails, the job is retried with exponential backoff. After the last attempt the document is marked as failed and the error is saved on it.

## How answering works

POST /ask turns the question into an embedding, finds the closest chunks by cosine distance using an HNSW index, and sends them to a local language model running in Ollama together with the question. The model is told to answer only from those sources and to say when it does not know.

## Why everything runs locally

No document leaves your machine: embeddings come from a sentence-transformers model and answers from an Ollama model, both running on your own hardware. There is no API key and no cost per question.
