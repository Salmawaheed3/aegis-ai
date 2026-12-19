"""Settings loader: YAML files in config/, with a few env-var overrides."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(os.getenv("AEGIS_CONFIG_DIR", ROOT / "config"))


def _load(name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings:
    def __init__(self) -> None:
        s = _load("settings.yaml")
        self.raw = s
        self.app_name: str = s["app"]["name"]
        self.version: str = s["app"]["version"]
        self.runtime_dir = ROOT / os.getenv("AEGIS_RUNTIME_DIR", s["app"]["runtime_dir"])
        self.documents_dir = ROOT / s["app"]["documents_dir"]

        m = s["model"]
        self.model_provider: str = os.getenv("AEGIS_MODEL_PROVIDER", m["provider"])
        self.ollama_url: str = os.getenv("OLLAMA_HOST_URL", m["base_url"])
        self.llm: dict[str, Any] = m["llm"]
        self.llm["model"] = os.getenv("AEGIS_LLM_MODEL", self.llm["model"])
        self.embedding: dict[str, Any] = m["embedding"]
        self.embedding["model"] = os.getenv("AEGIS_EMBED_MODEL", self.embedding["model"])
        self.max_retries: int = m.get("max_retries", 1)
        self.max_concurrent_calls: int = m.get("max_concurrent_calls", 1)

        self.retrieval: dict[str, Any] = s["retrieval"]
        self.max_tasks: int = s["orchestrator"]["max_tasks"]

        self.users_cfg = _load("users.yaml")
        self.policies = _load("policies.yaml")

        self.runtime_dir.mkdir(parents=True, exist_ok=True)

    @property
    def db_path(self) -> Path:
        return self.runtime_dir / "aegis.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.runtime_dir / "checkpoints.db"

    @property
    def vector_dir(self) -> Path:
        return self.runtime_dir / "vectors"

    @property
    def published_dir(self) -> Path:
        p = self.runtime_dir / "published"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def clearance_rank(self, level: str) -> int:
        return self.policies["classification_levels"].index(level)


@lru_cache
def get_settings() -> Settings:
    return Settings()
