"""Analysis Agent: metrics are computed by a deterministic tool; the model only interprets them."""
from __future__ import annotations

import json

from pydantic import BaseModel, Field

from app.agents.base import AgentContext, AgentResult, BaseAgent, unverified_percentages


class AnalysisOutput(BaseModel):
    key_trends: list[str] = Field(description="Main trends, each quoting figures from the metrics")
    insights: list[str] = Field(description="Business insights derived from the metrics and findings")
    assumptions: list[str]
    limitations: list[str]


class AnalysisAgent(BaseAgent):
    def execute(self, ctx: AgentContext) -> AgentResult:
        metrics = ctx.tools.call("sales_metrics")
        research_context = _dependency_findings(ctx)

        out: AnalysisOutput = self.llm_json(
            ctx, AnalysisOutput,
            system=("Interpret the computed metrics. Quote only numbers that appear in the metrics JSON; never calculate new totals, shares or percentages yourself (shares are already provided). "
                    "Maximum 5 trends and 5 insights. Use qualitative document findings, when given, to explain the numbers."),
            user=f"Task: {ctx.instruction}\n\nComputed metrics (authoritative):\n{json.dumps(metrics, ensure_ascii=False)}"
                 + (f"\n\nDocument findings:\n{research_context}" if research_context else ""),
        )

        warnings = unverified_percentages(out.key_trends + out.insights, metrics)
        return AgentResult(
            agent_id=self.id,
            status="success",
            result={"metrics": metrics, **out.model_dump()},
            sources=[{"doc_id": metrics["dataset"], "title": "Sales dataset 2026", "type": "dataset"}],
            confidence=0.8 if not warnings else 0.5,
            warnings=warnings,
        )


def _dependency_findings(ctx: AgentContext) -> str:
    lines = []
    for r in ctx.dependency_results.values():
        for f in r.result.get("findings", []):
            lines.append(f"- {f['statement']}")
    return "\n".join(lines[:8])
