"""Model Gateway (ADR-003, Section 7).

MVP: one local LLM + one embedding model, no routing. Agents still call the gateway,
never a runtime directly, so routing/profiles can be added later through configuration only.

Responsibilities implemented: normalized interface, timeouts, bounded repair retry,
schema validation, concurrency limit for a single CPU model, and audit of every call."""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings
from app.core.errors import ModelError
from app.governance import audit
from app.models.providers import FakeProvider, ModelProvider, OllamaProvider

log = logging.getLogger("gateway")
T = TypeVar("T", bound=BaseModel)


class ModelGateway:
    def __init__(self, provider: ModelProvider, settings: Settings) -> None:
        self.provider = provider
        self.s = settings
        self._sem = threading.BoundedSemaphore(settings.max_concurrent_calls)
        self._health_cache: tuple[float, dict] | None = None

    # ---------- text generation ----------
    def chat(self, messages: list[dict], *, temperature: float | None = None,
             json_schema: dict | None = None, caller: str = "unknown") -> str:
        llm = self.s.llm
        options = {"temperature": llm["temperature"] if temperature is None else temperature,
                   "num_ctx": llm["num_ctx"], "num_predict": llm.get("num_predict", -1)}
        t0 = time.perf_counter()
        with self._sem:  # resource contention control: queue instead of overloading the CPU
            try:
                resp = self.provider.chat(messages, model=llm["model"], json_schema=json_schema,
                                          options=options, think=llm.get("think"), timeout_s=llm["timeout_s"])
            except ModelError as e:
                audit.record("model_gateway", "model_call_failed", {"caller": caller, "model": llm["model"], "error": str(e)})
                raise
        latency = round(time.perf_counter() - t0, 2)
        audit.record("model_gateway", "model_call", {
            "caller": caller, "provider": self.provider.name, "model": resp["model"],
            "latency_s": latency, "prompt_tokens": resp.get("prompt_tokens"), "output_tokens": resp.get("output_tokens"),
        })
        log.info("model_call caller=%s latency=%ss out_tokens=%s", caller, latency, resp.get("output_tokens"))
        return resp["content"]

    def chat_json(self, messages: list[dict], schema: type[T], *, temperature: float | None = None,
                  caller: str = "unknown") -> T:
        """Structured output: constrained decoding + Pydantic validation + bounded repair retry."""
        json_schema = schema.model_json_schema()
        attempt_messages = list(messages)
        last_err = ""
        for attempt in range(self.s.max_retries + 1):
            raw = self.chat(attempt_messages, temperature=temperature, json_schema=json_schema, caller=caller)
            try:
                return schema.model_validate_json(_strip_fences(raw))
            except (ValidationError, json.JSONDecodeError) as e:
                last_err = str(e)[:500]
                audit.record("model_gateway", "invalid_model_output", {"caller": caller, "attempt": attempt, "error": last_err})
                attempt_messages = messages + [
                    {"role": "assistant", "content": raw[:2000]},
                    {"role": "user", "content": f"Your output was invalid: {last_err}\nReturn ONLY valid JSON matching the schema."},
                ]
        raise ModelError(f"model output failed validation after retries: {last_err}")

    # ---------- embeddings ----------
    def embed(self, texts: list[str], caller: str = "unknown") -> list[list[float]]:
        emb = self.s.embedding
        t0 = time.perf_counter()
        with self._sem:
            vectors = self.provider.embed(texts, model=emb["model"], timeout_s=emb["timeout_s"])
        audit.record("model_gateway", "embedding_call", {
            "caller": caller, "model": emb["model"], "count": len(texts), "latency_s": round(time.perf_counter() - t0, 2)})
        return vectors

    def health(self) -> dict[str, Any]:
        now = time.monotonic()
        if self._health_cache and now - self._health_cache[0] < 15:   # avoid probing a busy runtime every poll
            return dict(self._health_cache[1])
        h = self.provider.health()
        required = [self.s.llm["model"], self.s.embedding["model"]]
        available = h.get("models", [])
        h["provider"] = self.provider.name
        h["required_models"] = {m: (self.provider.name == "fake" or _has_model(available, m)) for m in required}
        h["ready"] = h.get("reachable", False) and all(h["required_models"].values())
        self._health_cache = (now, dict(h))
        return h


def _has_model(available: list[str], wanted: str) -> bool:
    w = wanted if ":" in wanted else f"{wanted}:latest"
    return any(a == w or a == wanted for a in available)


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    return t.strip()


_gateway: ModelGateway | None = None


def get_gateway() -> ModelGateway:
    global _gateway
    if _gateway is None:
        s = get_settings()
        provider: ModelProvider = FakeProvider() if s.model_provider == "fake" else OllamaProvider(s.ollama_url)
        _gateway = ModelGateway(provider, s)
    return _gateway


def set_gateway(gw: ModelGateway | None) -> None:
    """Dependency injection hook (tests)."""
    global _gateway
    _gateway = gw
