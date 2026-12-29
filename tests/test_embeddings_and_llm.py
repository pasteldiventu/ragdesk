import json
import math
import uuid

import httpx
import pytest

from app.embeddings import HashEmbedder
from app.llm import EchoLLM, LLMError, OllamaLLM
from app.rag import RetrievedChunk, build_prompt


def _cosine(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hash_embedder_is_normalized_and_deterministic():
    embedder = HashEmbedder(64)
    a = embedder.embed_query("Path parameters in FastAPI")
    assert len(a) == 64
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-9)
    assert a == embedder.embed_documents(["Path parameters in FastAPI"])[0]


def test_hash_embedder_puts_shared_words_closer():
    embedder = HashEmbedder(384)
    query = embedder.embed_query("how do path parameters work")
    related = embedder.embed_query("path parameters are declared in the route")
    unrelated = embedder.embed_query("background tasks send emails later")
    assert _cosine(query, related) > _cosine(query, unrelated)


def _chunk(content: str, title: str = "Doc") -> RetrievedChunk:
    return RetrievedChunk(1, uuid.uuid4(), title, None, 0, content, 0.9)


def test_prompt_numbers_sources():
    prompt = build_prompt("What?", [_chunk("first", "A"), _chunk("second", "B")])
    assert "[1] first\n(from: A)" in prompt
    assert "[2] second\n(from: B)" in prompt
    assert prompt.endswith("Question: What?\n\nAnswer:")


def test_echo_llm_returns_first_source():
    prompt = build_prompt("What?", [_chunk("the answer is 42"), _chunk("other")])
    assert EchoLLM().generate("system", prompt).startswith("the answer is 42")


def test_ollama_client_sends_chat_request():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": " Hi [1] "}})

    llm = OllamaLLM("http://ollama:11434", "llama3.2:3b", transport=httpx.MockTransport(handler))
    assert llm.generate("be nice", "question") == "Hi [1]"
    assert seen["path"] == "/api/chat"
    assert seen["body"]["model"] == "llama3.2:3b"
    assert seen["body"]["stream"] is False
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]


def test_ollama_errors_become_llm_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    llm = OllamaLLM("http://ollama:11434", "missing", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError, match="404"):
        llm.generate("s", "p")
