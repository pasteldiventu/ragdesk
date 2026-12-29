"""Text generation clients. The default talks to a local Ollama server."""

from functools import lru_cache
from typing import Protocol

import httpx

from app.config import Settings, get_settings


class LLMError(RuntimeError):
    """The language model could not produce an answer."""


class LLM(Protocol):
    model: str

    def generate(self, system: str, prompt: str) -> str: ...


class OllamaLLM:
    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.1,
        timeout: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def generate(self, system: str, prompt: str) -> str:
        body = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": self.temperature},
        }
        try:
            response = self._client.post("/api/chat", json=body)
            response.raise_for_status()
            content = response.json()["message"]["content"]
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise LLMError(f"Ollama returned {exc.response.status_code}: {detail}") from exc
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise LLMError(f"Could not get an answer from Ollama: {exc}") from exc
        return content.strip()


class EchoLLM:
    """Returns the first source as the answer. For tests and for running without a model."""

    model = "echo"

    def generate(self, system: str, prompt: str) -> str:
        marker = "[1] "
        start = prompt.find(marker)
        if start == -1:
            return "I don't know based on the provided documents."
        excerpt = prompt[start + len(marker) :].split("\n\n[", 1)[0].strip()
        return f"{excerpt[:300]} [1]"


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "echo":
        return EchoLLM()
    return OllamaLLM(
        settings.ollama_base_url,
        settings.llm_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )


@lru_cache
def get_llm() -> LLM:
    """FastAPI dependency."""
    return build_llm(get_settings())
