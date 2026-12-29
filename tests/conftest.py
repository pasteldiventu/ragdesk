"""Test setup.

Unit tests run anywhere. Tests marked `db` need PostgreSQL with pgvector:

    docker compose up -d db
    TEST_DATABASE_URL=postgresql+psycopg://ragdesk:ragdesk@localhost:5432/ragdesk_test pytest

They are skipped when TEST_DATABASE_URL is not set.
"""

import os
from collections.abc import Iterator

# Tests never download a model or call Ollama.
os.environ.setdefault("EMBEDDING_PROVIDER", "hash")
os.environ.setdefault("LLM_PROVIDER", "echo")

import pytest  # noqa: E402
from sqlalchemy import Engine, create_engine, text  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402

from app.config import Settings, get_settings  # noqa: E402
from app.embeddings import HashEmbedder  # noqa: E402
from app.llm import EchoLLM  # noqa: E402

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")


@pytest.fixture
def settings() -> Settings:
    return get_settings()


@pytest.fixture
def embedder(settings: Settings) -> HashEmbedder:
    return HashEmbedder(settings.embedding_dim)


@pytest.fixture
def llm() -> EchoLLM:
    return EchoLLM()


def _ensure_database(url: str) -> None:
    parsed = make_url(url)
    admin = create_engine(parsed.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        exists = conn.scalar(
            text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": parsed.database}
        )
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{parsed.database}"'))
    admin.dispose()


@pytest.fixture(scope="session")
def db_engine() -> Iterator[Engine]:
    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL is not set")
    from alembic import command
    from alembic.config import Config

    _ensure_database(TEST_DATABASE_URL)
    config = Config("alembic.ini")
    config.attributes["database_url"] = TEST_DATABASE_URL
    config.attributes["configure_logger"] = False
    command.downgrade(config, "base")
    command.upgrade(config, "head")  # the tests run against the real migration

    engine = create_engine(TEST_DATABASE_URL)
    yield engine
    engine.dispose()


@pytest.fixture
def session_factory(db_engine: Engine) -> Iterator[sessionmaker[Session]]:
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE jobs, chunks, documents RESTART IDENTITY CASCADE"))
    yield sessionmaker(bind=db_engine, expire_on_commit=False)


@pytest.fixture
def session(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    with session_factory() as s:
        yield s
