"""Workflow service: starts and resumes workflows; the API layer calls only this module."""
from __future__ import annotations

import logging
import threading

from langgraph.types import Command

from app.core.context import actor_var, request_id_var
from app.data import db
from app.governance import audit
from app.governance.auth import User
from app.orchestrator.graph import build_graph

log = logging.getLogger("service")
_graph = None
_graph_lock = threading.Lock()


def get_graph():
    global _graph
    with _graph_lock:
        if _graph is None:
            _graph = build_graph()
    return _graph


def reset_graph() -> None:
    global _graph
    _graph = None


def _config(request_id: str) -> dict:
    return {"configurable": {"thread_id": request_id}}


def submit(user: User, query: str) -> str:
    rid = db.create_request(user.id, query)
    audit.record("api", "request_received", {"query_chars": len(query)}, request_id=rid, actor=user.id)
    return rid


def run(request_id: str, user: User, query: str) -> None:
    """Run a workflow until it finishes or pauses for approval (called in a background thread)."""
    request_id_var.set(request_id)
    actor_var.set(user.id)
    db.update_request(request_id, status="running")
    initial = {"request_id": request_id, "user_id": user.id, "user_role": user.role,
               "user_clearance": user.clearance, "user_query": query, "errors": [], "warnings": []}
    _invoke(request_id, initial)


def resume(request_id: str, approval_id: str, decision: str, reviewer: User, comment: str | None) -> None:
    request_id_var.set(request_id)
    actor_var.set(reviewer.id)
    db.update_request(request_id, status="running")
    _invoke(request_id, Command(resume={"approval_id": approval_id, "decision": decision,
                                        "reviewer_id": reviewer.id, "comment": comment}))


def _invoke(request_id: str, payload) -> None:
    graph = get_graph()
    try:
        graph.invoke(payload, _config(request_id))
        snapshot = graph.get_state(_config(request_id))
        if snapshot.next:   # paused at an interrupt (human_review)
            log.info("workflow paused for approval at %s", snapshot.next)
    except Exception as e:  # noqa: BLE001 - surface failure as a request status, never crash the server
        log.exception("workflow failed")
        audit.record("orchestrator", "workflow_failed", {"error": f"{type(e).__name__}: {e}"})
        db.update_request(request_id, status="failed", error=f"{type(e).__name__}: {e}")
