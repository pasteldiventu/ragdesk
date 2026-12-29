"""Embedding providers. Both return L2-normalized vectors, so cosine distance works directly."""

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

from app.config import Settings, get_settings


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Runs a sentence-transformers model locally (CPU is fine for small models)."""

    def __init__(self, model_name: str, dim: int, batch_size: int = 32) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "sentence-transformers is not installed. Run `pip install .[local]` "
                "or set EMBEDDING_PROVIDER=hash for development."
            ) from exc
        self.model = SentenceTransformer(model_name)
        actual = self.model.get_sentence_embedding_dimension()
        if actual != dim:
            raise ValueError(
                f"{model_name} produces {actual}-dimensional vectors but EMBEDDING_DIM={dim}"
            )
        self.dim = dim
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


_TOKEN = re.compile(r"\w+", re.UNICODE)


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder.

    Not semantic, but texts that share words end up close together, which is enough for tests
    and for running the whole pipeline without downloading a model.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hash":
        return HashEmbedder(settings.embedding_dim)
    return SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_dim)


@lru_cache
def get_embedder() -> Embedder:
    """FastAPI dependency. The model is loaded once per process."""
    return build_embedder(get_settings())
