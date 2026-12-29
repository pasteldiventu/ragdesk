from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every setting can be overridden with an environment variable of the same name."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://ragdesk:ragdesk@localhost:5432/ragdesk"

    # Embeddings. "hash" is a dependency-free embedder for tests and offline development.
    embedding_provider: Literal["sentence-transformers", "hash"] = "sentence-transformers"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    # Must match the model output size. Changing it needs a new migration for chunks.embedding.
    embedding_dim: int = 384

    # Text generation. "echo" returns the retrieved context without calling a model.
    llm_provider: Literal["ollama", "echo"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2:3b"
    llm_temperature: float = 0.1
    llm_timeout_seconds: float = 180.0

    # Retrieval.
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    max_upload_bytes: int = 5_000_000

    # Worker.
    worker_poll_seconds: float = 1.0
    job_max_attempts: int = 3
    job_stale_after_seconds: int = 600


@lru_cache
def get_settings() -> Settings:
    return Settings()
