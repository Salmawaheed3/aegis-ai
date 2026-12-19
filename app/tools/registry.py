"""Controlled Tool Registry.

Agents never import tools directly. They receive a ToolAccessor limited to the tools
in their manifest allowlist; any other call is denied and audited (least privilege)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from app.core.errors import PermissionDenied
from app.governance import audit


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    read_only: bool = True


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def accessor(self, agent_id: str, allowed: list[str], context: dict[str, Any]) -> "ToolAccessor":
        return ToolAccessor(self, agent_id, set(allowed), context)


class ToolAccessor:
    def __init__(self, registry: ToolRegistry, agent_id: str, allowed: set[str], context: dict[str, Any]) -> None:
        self._registry = registry
        self._agent_id = agent_id
        self._allowed = allowed
        self._context = context  # e.g. effective clearance, injected by the orchestrator, not the agent

    def call(self, name: str, **kwargs: Any) -> Any:
        if name not in self._allowed:
            audit.record("tool_registry", "tool_denied", {"agent": self._agent_id, "tool": name})
            raise PermissionDenied(f"agent '{self._agent_id}' is not allowed to use tool '{name}'")
        tool = self._registry.get(name)
        result = tool.func(context=self._context, **kwargs)
        audit.record("tool_registry", "tool_call", {
            "agent": self._agent_id, "tool": name,
            "args": {k: (v if len(str(v)) < 200 else str(v)[:200] + "...") for k, v in kwargs.items()},
        })
        return result


_registry: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        from app.tools.retrieval import retrieval_tool
        from app.tools.sales_data import sales_metrics_tool
        _registry = ToolRegistry()
        _registry.register(retrieval_tool)
        _registry.register(sales_metrics_tool)
    return _registry
