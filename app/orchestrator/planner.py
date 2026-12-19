"""Task planner: the model proposes a plan, the platform validates and bounds it.

If the model output is invalid or the model is unavailable, a deterministic rule-based
plan is used so the workflow degrades gracefully instead of failing."""
from __future__ import annotations

import logging
from typing import Optional

from pydantic import BaseModel, Field

from app.agents.registry import AgentRegistry
from app.core.errors import ModelError
from app.governance import audit
from app.models.gateway import ModelGateway

log = logging.getLogger("planner")


class PlannedTask(BaseModel):
    id: str = Field(description="Short id like t1, t2")
    agent: str = Field(description="One of the available agent ids")
    instruction: str = Field(description="Specific, self-contained instruction for that agent")
    depends_on: list[str] = Field(default_factory=list, description="Ids of earlier tasks whose results are needed")


class PlanOutput(BaseModel):
    tasks: list[PlannedTask]
    protected_action: Optional[str] = Field(None, description="'publish_report' if the user asks to publish, send, share or distribute; otherwise null")


PLANNER_PROMPT = """You are the task planner of an enterprise multi-agent platform.
Break the user request into the minimum number of tasks (1 to {max_tasks}) and assign each to one agent.

Available agents:
{agents}

Rules:
- Use only the agent ids listed above.
- A task may depend only on tasks listed before it.
- Use 'information' alone for a simple factual question.
- For a report: research and/or analysis first, then creative depending on them.

Example request: "Analyze Q3 sales and prepare a management report"
Example plan: {{"tasks": [
 {{"id": "t1", "agent": "research", "instruction": "Find documented context about Q3 sales performance, strategy and issues", "depends_on": []}},
 {{"id": "t2", "agent": "analysis", "instruction": "Analyze sales metrics and trends by quarter, region and product", "depends_on": ["t1"]}},
 {{"id": "t3", "agent": "creative", "instruction": "Write a management report with findings and recommendations", "depends_on": ["t1", "t2"]}}
], "protected_action": null}}"""


def plan(query: str, registry: AgentRegistry, gateway: ModelGateway, max_tasks: int) -> tuple[list[dict], Optional[str], str]:
    """Return (tasks, protected_action_suggestion, source)."""
    try:
        out = gateway.chat_json(
            [{"role": "system", "content": PLANNER_PROMPT.format(max_tasks=max_tasks, agents=registry.describe_for_planner())},
             {"role": "user", "content": query}],
            PlanOutput, temperature=0.0, caller="planner",
        )
        tasks = validate_plan([t.model_dump() for t in out.tasks], registry, max_tasks)
        return tasks, out.protected_action, "model"
    except (ModelError, ValueError) as e:
        log.warning("planner fallback: %s", e)
        audit.record("orchestrator", "planner_fallback", {"reason": str(e)[:300]})
        return fallback_plan(query, registry), None, "fallback"


def validate_plan(tasks: list[dict], registry: AgentRegistry, max_tasks: int) -> list[dict]:
    if not tasks:
        raise ValueError("empty plan")
    tasks = tasks[:max_tasks]
    seen: set[str] = set()
    for i, t in enumerate(tasks):
        t["id"] = t.get("id") or f"t{i + 1}"
        if t["id"] in seen:
            t["id"] = f"t{i + 1}"
        if not registry.has(t["agent"]):
            raise ValueError(f"unknown agent '{t['agent']}'")
        t["depends_on"] = [d for d in t.get("depends_on", []) if d in seen]   # only earlier tasks: no cycles
        if t["agent"] == "creative" and not t["depends_on"]:
            t["depends_on"] = list(seen)
        seen.add(t["id"])
    return tasks


REPORT_WORDS = ("report", "summary", "draft", "memo", "تقرير", "ملخص")
ANALYSIS_WORDS = ("analy", "trend", "performance", "revenue", "sales", "compare", "growth", "تحليل", "مبيعات")


def fallback_plan(query: str, registry: AgentRegistry) -> list[dict]:
    q = query.lower()
    tasks: list[dict] = []
    if any(w in q for w in ANALYSIS_WORDS) or any(w in q for w in REPORT_WORDS):
        if registry.has("research"):
            tasks.append({"id": "t1", "agent": "research", "instruction": query, "depends_on": []})
        if registry.has("analysis") and any(w in q for w in ANALYSIS_WORDS):
            tasks.append({"id": f"t{len(tasks) + 1}", "agent": "analysis", "instruction": query,
                          "depends_on": [t["id"] for t in tasks]})
        if registry.has("creative") and any(w in q for w in REPORT_WORDS):
            tasks.append({"id": f"t{len(tasks) + 1}", "agent": "creative", "instruction": query,
                          "depends_on": [t["id"] for t in tasks]})
    if not tasks:
        tasks = [{"id": "t1", "agent": "information", "instruction": query, "depends_on": []}]
    return tasks
