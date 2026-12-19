"""Agent Registry (Section 6.3). Agents are discovered from YAML manifests:
adding an agent = one Python class + one manifest file; no orchestrator change."""
from __future__ import annotations

import importlib
import logging
from pathlib import Path

import yaml

from app.agents.base import AgentManifest, BaseAgent

log = logging.getLogger("registry")
MANIFEST_DIR = Path(__file__).parent / "manifests"


class AgentRegistry:
    def __init__(self, manifest_dir: Path = MANIFEST_DIR) -> None:
        self._agents: dict[str, BaseAgent] = {}
        for path in sorted(manifest_dir.glob("*.yaml")):
            manifest = AgentManifest(**yaml.safe_load(path.read_text(encoding="utf-8")))
            if not manifest.enabled:
                log.info("agent %s disabled, skipping", manifest.id)
                continue
            module_name, class_name = manifest.class_path.split(":")
            cls = getattr(importlib.import_module(module_name), class_name)
            if not issubclass(cls, BaseAgent):
                raise TypeError(f"{manifest.class_path} does not implement BaseAgent")
            self._agents[manifest.id] = cls(manifest)
            log.info("registered agent %s v%s", manifest.id, manifest.version)

    def get(self, agent_id: str) -> BaseAgent:
        return self._agents[agent_id]

    def has(self, agent_id: str) -> bool:
        return agent_id in self._agents

    def ids(self) -> list[str]:
        return list(self._agents)

    def manifests(self) -> list[AgentManifest]:
        return [a.manifest for a in self._agents.values()]

    def describe_for_planner(self) -> str:
        return "\n".join(
            f"- {m.id}: {m.description} (task types: {', '.join(m.task_types)})" for m in self.manifests()
        )


_registry: AgentRegistry | None = None


def get_agent_registry() -> AgentRegistry:
    global _registry
    if _registry is None:
        _registry = AgentRegistry()
    return _registry
