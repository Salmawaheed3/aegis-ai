"""Shared workflow state (Section 8.1). Kept JSON-serializable for the checkpointer."""
from __future__ import annotations

from typing import Any, TypedDict


class WorkflowState(TypedDict, total=False):
    request_id: str
    user_id: str
    user_role: str
    user_clearance: str
    user_query: str
    task_plan: list[dict[str, Any]]          # [{id, agent, instruction, depends_on, clearance}]
    planner_source: str                      # "model" | "fallback"
    selected_agents: list[str]
    agent_results: dict[str, dict[str, Any]] # task_id -> AgentResult.model_dump()
    retrieved_sources: list[dict[str, Any]]
    warnings: list[str]
    validation_status: str                   # pending | passed | passed_with_warnings | failed
    protected_action: str | None
    approval_id: str | None
    approval_status: str                     # not_required | pending | approved | rejected
    action_result: dict[str, Any] | None
    final_response: dict[str, Any] | None
    errors: list[str]
