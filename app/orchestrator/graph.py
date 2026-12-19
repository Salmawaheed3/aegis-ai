"""LangGraph orchestrator (ADR-001, Section 8).

validate_request -> plan -> route -> execute -> aggregate -> validate_output
   -> [request_approval -> human_review (interrupt) -> execute_action] -> finalize

The human_review node pauses the workflow with interrupt(); state is persisted by the
SQLite checkpointer, so the workflow resumes exactly where it stopped after a decision."""
from __future__ import annotations

import functools
import hashlib
import json
import sqlite3
from typing import Any, Callable

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.base import AgentContext, AgentResult
from app.agents.registry import get_agent_registry
from app.core.config import get_settings
from app.core.context import actor_var, request_id_var
from app.core.errors import ValidationFailed
from app.data import db
from app.governance import audit, policy
from app.models.gateway import get_gateway
from app.orchestrator import planner
from app.orchestrator.state import WorkflowState
from app.tools.registry import get_tool_registry


def node(name: str) -> Callable:
    """Bind request context for every node (nodes may run in worker threads) and audit node entry."""
    def deco(fn: Callable[[WorkflowState], dict]) -> Callable[[WorkflowState], dict]:
        @functools.wraps(fn)
        def wrapper(state: WorkflowState) -> dict:
            request_id_var.set(state.get("request_id"))
            actor_var.set(state.get("user_id", "system"))
            audit.record("orchestrator", "node_entered", {"node": name})
            return fn(state)
        return wrapper
    return deco


# ---------------- nodes ----------------
@node("validate_request")
def validate_request(state: WorkflowState) -> dict:
    try:
        q = policy.validate_request(state["user_query"])
        return {"user_query": q, "errors": []}
    except ValidationFailed as e:
        audit.record("policy", "request_rejected", {"reason": str(e)})
        return {"errors": [f"validation: {e}"], "validation_status": "failed"}


@node("plan")
def plan(state: WorkflowState) -> dict:
    s = get_settings()
    tasks, suggested_action, source = planner.plan(state["user_query"], get_agent_registry(), get_gateway(), s.max_tasks)
    action = policy.detect_protected_action(state["user_query"], suggested_action)
    audit.record("orchestrator", "plan_created", {"source": source, "tasks": tasks, "protected_action": action})
    return {"task_plan": tasks, "planner_source": source, "protected_action": action}


@node("route")
def route(state: WorkflowState) -> dict:
    registry = get_agent_registry()
    routed = []
    for t in state["task_plan"]:
        manifest = registry.get(t["agent"]).manifest
        t = {**t, "clearance": policy.effective_clearance(state["user_clearance"], manifest.data_scope)}
        routed.append(t)
    audit.record("orchestrator", "tasks_routed", {"routes": [(t["id"], t["agent"], t["clearance"]) for t in routed]})
    return {"task_plan": routed, "selected_agents": sorted({t["agent"] for t in routed})}


@node("execute")
def execute(state: WorkflowState) -> dict:
    """Sequential execution in dependency order. With a single local CPU model, parallel agent calls
    would only queue at the gateway, so sequential is simpler and equally fast (MVP decision)."""
    registry, tools, gw = get_agent_registry(), get_tool_registry(), get_gateway()
    results: dict[str, dict] = {}
    for t in state["task_plan"]:
        agent = registry.get(t["agent"])
        deps = {d: AgentResult(**results[d]) for d in t["depends_on"] if d in results}
        ctx = AgentContext(
            request_id=state["request_id"], task_id=t["id"], instruction=t["instruction"], user_query=state["user_query"],
            tools=tools.accessor(agent.id, agent.manifest.allowed_tools, {"clearance": t["clearance"]}),
            gateway=gw, dependency_results=deps,
        )
        results[t["id"]] = agent.run(ctx).model_dump()
    return {"agent_results": results}


@node("aggregate")
def aggregate(state: WorkflowState) -> dict:
    sources, seen, warnings = [], set(), []
    for task_id, r in state["agent_results"].items():
        for s in r["sources"]:
            key = s.get("chunk_id") or s.get("doc_id")
            if key not in seen:
                seen.add(key)
                sources.append(s)
        warnings += [f"[{r['agent_id']}] {w}" for w in r["warnings"]]
        if r["error"]:
            warnings.append(f"[{r['agent_id']}] failed: {r['error']}")
    return {"retrieved_sources": sources, "warnings": warnings}


@node("validate_output")
def validate_output(state: WorkflowState) -> dict:
    results = list(state["agent_results"].values())
    if not results or all(r["status"] == "failed" for r in results):
        status = "failed"
    elif any(r["status"] != "success" for r in results) or state.get("warnings"):
        status = "passed_with_warnings"
    else:
        status = "passed"
    evidence_agents = [r for r in results if r["agent_id"] in ("research", "information")]
    extra = []
    if evidence_agents and not any(r["sources"] for r in evidence_agents):
        extra.append("No supporting evidence was found in authorized documents.")
    audit.record("orchestrator", "output_validated", {"status": status})
    return {"validation_status": status, "warnings": state.get("warnings", []) + extra,
            "approval_status": "not_required"}


@node("request_approval")
def request_approval(state: WorkflowState) -> dict:
    payload = _action_payload(state)
    version = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    approval_id = db.create_approval(state["request_id"], state["protected_action"], version, payload)
    db.update_request(state["request_id"], status="pending_approval", result=_build_final(state, "pending"))
    audit.record("governance", "approval_requested", {"approval_id": approval_id, "action": state["protected_action"],
                                                      "action_version": version})
    return {"approval_id": approval_id, "approval_status": "pending"}


@node("human_review")
def human_review(state: WorkflowState) -> dict:
    # Pauses here. Nothing above interrupt() has side effects, because the node re-runs on resume.
    decision: dict = interrupt({"approval_id": state["approval_id"], "action": state["protected_action"]})
    approval = next((a for a in db.list_approvals() if a["id"] == state["approval_id"]), None)
    current_version = hashlib.sha256(json.dumps(_action_payload(state), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    valid = (approval is not None and approval["status"] == decision.get("decision")
             and approval["reviewer_id"] == decision.get("reviewer_id") and approval["action_version"] == current_version)
    status = decision["decision"] if valid else "rejected"
    audit.record("governance", "approval_decision_applied", {
        "approval_id": state["approval_id"], "decision": status, "reviewer": decision.get("reviewer_id"),
        "comment": decision.get("comment"), "binding_valid": valid}, actor=decision.get("reviewer_id"))
    return {"approval_status": status}


@node("execute_action")
def execute_action(state: WorkflowState) -> dict:
    """The protected action itself. MVP: 'publish' = write the approved report to the published folder."""
    payload = _action_payload(state)
    path = get_settings().published_dir / f"{state['request_id']}.md"
    path.write_text(payload["content"], encoding="utf-8")
    approval = next((a for a in db.list_approvals() if a["id"] == state["approval_id"]), {})
    audit.record("governance", "protected_action_executed", {
        "action": state["protected_action"], "output": path.name,
        "approval_id": state["approval_id"], "approved_by": approval.get("reviewer_id")})
    return {"action_result": {"action": state["protected_action"], "status": "executed", "output": str(path)}}


@node("finalize")
def finalize(state: WorkflowState) -> dict:
    approval = state.get("approval_status", "not_required")
    if state.get("validation_status") == "failed":
        status = "failed"
    elif approval == "rejected":
        status = "rejected"
    else:
        status = "completed"
    final = _build_final(state, approval)
    db.update_request(state["request_id"], status=status, result=final,
                      error="; ".join(state.get("errors", [])) or None)
    audit.record("orchestrator", "workflow_finished", {"status": status, "approval_status": approval})
    return {"final_response": final}


# ---------------- helpers ----------------
def _primary_output(state: WorkflowState) -> dict[str, Any]:
    results = state.get("agent_results", {})
    for r in results.values():
        if r["agent_id"] == "creative" and r["status"] != "failed":
            return {"type": "report", "content": r["result"]["markdown"]}
    for r in results.values():
        if r["agent_id"] == "information" and r["status"] != "failed":
            return {"type": "answer", "content": r["result"]["answer"], "uncertainty": r["result"].get("uncertainty")}
    parts = []
    for r in results.values():
        if r["status"] == "failed":
            continue
        if "summary" in r["result"]:
            parts.append(r["result"]["summary"])
            parts += [f"- {f['statement']}" for f in r["result"].get("findings", [])]
        if "key_trends" in r["result"]:
            parts += [f"- {x}" for x in r["result"]["key_trends"] + r["result"]["insights"]]
    return {"type": "findings", "content": "\n".join(parts) or "No result could be produced."}


def _action_payload(state: WorkflowState) -> dict:
    out = _primary_output(state)
    return {"action": state.get("protected_action"), "content": out["content"], "sources": state.get("retrieved_sources", [])}


def _build_final(state: WorkflowState, approval_status: str) -> dict:
    return {
        "output": _primary_output(state),
        "label": "AI-generated recommendation. Final decisions remain with authorized staff.",
        "validation_status": state.get("validation_status"),
        "warnings": state.get("warnings", []),
        "sources": state.get("retrieved_sources", []),
        "plan": [{k: t.get(k) for k in ("id", "agent", "instruction", "depends_on")} for t in state.get("task_plan", [])],
        "planner_source": state.get("planner_source"),
        "agents": {tid: {k: r[k] for k in ("agent_id", "status", "confidence", "warnings", "error", "duration_s")}
                   for tid, r in state.get("agent_results", {}).items()},
        "protected_action": state.get("protected_action"),
        "approval_status": approval_status,
        "action_result": state.get("action_result"),
        "errors": state.get("errors", []),
    }


# ---------------- graph ----------------
def _after_validate_request(state: WorkflowState) -> str:
    return "finalize" if state.get("validation_status") == "failed" else "plan"


def _after_validate_output(state: WorkflowState) -> str:
    if state["validation_status"] == "failed":
        return "finalize"
    return "request_approval" if state.get("protected_action") else "finalize"


def _after_review(state: WorkflowState) -> str:
    return "execute_action" if state["approval_status"] == "approved" else "finalize"


def build_graph(checkpoint_path: str | None = None):
    g = StateGraph(WorkflowState)
    for name, fn in [("validate_request", validate_request), ("plan", plan), ("route", route), ("execute", execute),
                     ("aggregate", aggregate), ("validate_output", validate_output),
                     ("request_approval", request_approval), ("human_review", human_review),
                     ("execute_action", execute_action), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "validate_request")
    g.add_conditional_edges("validate_request", _after_validate_request, ["plan", "finalize"])
    g.add_edge("plan", "route")
    g.add_edge("route", "execute")
    g.add_edge("execute", "aggregate")
    g.add_edge("aggregate", "validate_output")
    g.add_conditional_edges("validate_output", _after_validate_output, ["request_approval", "finalize"])
    g.add_edge("request_approval", "human_review")
    g.add_conditional_edges("human_review", _after_review, ["execute_action", "finalize"])
    g.add_edge("execute_action", "finalize")
    g.add_edge("finalize", END)

    conn = sqlite3.connect(checkpoint_path or str(get_settings().checkpoint_path), check_same_thread=False)
    return g.compile(checkpointer=SqliteSaver(conn))
