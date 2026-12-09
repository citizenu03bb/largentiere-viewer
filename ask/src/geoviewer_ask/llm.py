"""Local models through Ollama: a chat model and an embedding model."""

from __future__ import annotations

import os
from typing import Protocol

import httpx

OLLAMA_URL = os.environ.get("ASK_OLLAMA_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.environ.get("ASK_CHAT_MODEL", "gemma4:e4b-it-q4_K_M")
EMBED_MODEL = os.environ.get("ASK_EMBED_MODEL", "embeddinggemma")
# The 3D map and the chat model share the GPU: on a 6 GB card the browser stalls while
# the model stays loaded. Unload it soon after an answer, and embed on the CPU.
KEEP_ALIVE = os.environ.get("ASK_KEEP_ALIVE", "1m")
EMBED_ON_GPU = os.environ.get("ASK_EMBED_ON_GPU", "") == "1"


class ModelError(Exception):
    """A model replied, but with something the engine cannot use."""


class LLM(Protocol):
    model: str

    def chat(self, system: str, user: str, schema: dict | None = None) -> str: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaLLM:
    def __init__(self, url: str = OLLAMA_URL, model: str = CHAT_MODEL, embed_model: str = EMBED_MODEL):
        self.url = url.rstrip("/")
        self.model = model
        self.embed_model = embed_model
        self.http = httpx.Client(timeout=180)

    def chat(self, system: str, user: str, schema: dict | None = None) -> str:
        body = {
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": KEEP_ALIVE,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if schema:
            body["format"] = schema
        r = self.http.post(f"{self.url}/api/chat", json=body)
        r.raise_for_status()
        try:
            content = r.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ModelError(f"unexpected chat reply from Ollama: {exc!r}") from exc
        if not isinstance(content, str):
            raise ModelError("the chat reply has no text")
        return content

    def embed(self, texts: list[str]) -> list[list[float]]:
        body = {"model": self.embed_model, "input": texts, "keep_alive": KEEP_ALIVE}
        if not EMBED_ON_GPU:
            body["options"] = {"num_gpu": 0}
        r = self.http.post(f"{self.url}/api/embed", json=body)
        r.raise_for_status()
        try:
            vectors = r.json()["embeddings"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ModelError(f"unexpected embedding reply from Ollama: {exc!r}") from exc
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ModelError(f"asked for {len(texts)} embeddings, got {len(vectors) if isinstance(vectors, list) else 'none'}")
        return vectors

    def available(self) -> bool:
        try:
            names = {m["name"] for m in self.http.get(f"{self.url}/api/tags", timeout=3).json()["models"]}
        except (httpx.HTTPError, KeyError, ValueError):
            return False
        return self.model in names and any(n.split(":")[0] == self.embed_model.split(":")[0] for n in names)
