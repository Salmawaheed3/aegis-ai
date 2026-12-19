"""Model provider adapters. The gateway depends on this interface, never on a specific runtime."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Callable, Protocol

import httpx

from app.core.errors import ModelError


class ChatResponse(dict):
    """{'content': str, 'model': str, 'prompt_tokens': int|None, 'output_tokens': int|None}"""


class ModelProvider(Protocol):
    name: str

    def chat(self, messages: list[dict], *, model: str, json_schema: dict | None,
             options: dict[str, Any], think: bool | None, timeout_s: float) -> ChatResponse: ...

    def embed(self, texts: list[str], *, model: str, timeout_s: float) -> list[list[float]]: ...

    def health(self) -> dict[str, Any]: ...


class OllamaProvider:
    """Local Ollama runtime (http://localhost:11434). Production equivalent: vLLM/TGI adapter."""

    name = "ollama"

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def chat(self, messages, *, model, json_schema, options, think, timeout_s):
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "options": options}
        if json_schema is not None:
            body["format"] = json_schema           # constrained decoding to the schema
        if think is not None:
            body["think"] = think
        try:
            r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=timeout_s)
        except httpx.TimeoutException as e:
            raise ModelError(f"model timeout after {timeout_s}s") from e
        except httpx.HTTPError as e:
            raise ModelError(f"model runtime unreachable: {e}") from e
        if r.status_code != 200:
            raise ModelError(f"ollama error {r.status_code}: {r.text[:300]}")
        data = r.json()
        return ChatResponse(
            content=data.get("message", {}).get("content", ""),
            model=data.get("model", model),
            prompt_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
        )

    def embed(self, texts, *, model, timeout_s):
        try:
            r = httpx.post(f"{self.base_url}/api/embed", json={"model": model, "input": texts}, timeout=timeout_s)
        except httpx.HTTPError as e:
            raise ModelError(f"embedding runtime unreachable: {e}") from e
        if r.status_code != 200:
            raise ModelError(f"ollama embed error {r.status_code}: {r.text[:300]}")
        return r.json()["embeddings"]

    def health(self):
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=5)
            r.raise_for_status()
            return {"reachable": True, "models": [m["name"] for m in r.json().get("models", [])]}
        except Exception as e:  # noqa: BLE001
            return {"reachable": False, "error": str(e), "models": []}


class FakeProvider:
    """Deterministic offline stub used by tests and for running the pipeline without a model.

    `responder(messages, json_schema) -> dict|str` decides the reply."""

    name = "fake"

    def __init__(self, responder: Callable[[list[dict], dict | None], Any] | None = None) -> None:
        self.responder = responder or default_fake_responder
        self.calls: list[dict] = []

    def chat(self, messages, *, model, json_schema, options, think, timeout_s):
        self.calls.append({"messages": messages, "schema": json_schema})
        out = self.responder(messages, json_schema)
        content = out if isinstance(out, str) else json.dumps(out)
        return ChatResponse(content=content, model="fake", prompt_tokens=0, output_tokens=0)

    def embed(self, texts, *, model, timeout_s):
        return [_hash_embedding(t) for t in texts]

    def health(self):
        return {"reachable": True, "models": ["fake"]}


def _hash_embedding(text: str, dim: int = 64) -> list[float]:
    """Bag-of-words hashing embedding: crude but deterministic, good enough for tests."""
    vec = [0.0] * dim
    for tok in text.lower().split():
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def default_fake_responder(messages: list[dict], schema: dict | None) -> Any:
    """Produce a minimal valid object for any JSON schema (used when no custom responder is set)."""
    if schema is None:
        return "Fake response."
    return _example_for(schema, schema.get("$defs", {}))


def _example_for(s: dict, defs: dict) -> Any:
    if "$ref" in s:
        return _example_for(defs[s["$ref"].split("/")[-1]], defs)
    if "anyOf" in s:
        return _example_for(s["anyOf"][0], defs)
    t = s.get("type")
    if "enum" in s:
        return s["enum"][0]
    if t == "object":
        return {k: _example_for(v, defs) for k, v in s.get("properties", {}).items()}
    if t == "array":
        return [_example_for(s["items"], defs)] if s.get("minItems") else []
    if t == "string":
        return "example"
    if t in ("number", "integer"):
        return 0.5 if t == "number" else 1
    if t == "boolean":
        return False
    return None
