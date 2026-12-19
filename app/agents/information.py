"""Information Agent: concise factual answers from approved context, with uncertainty flags."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.agents.base import AgentContext, AgentResult, BaseAgent, format_documents, source_ref


class InformationOutput(BaseModel):
    answer: str = Field(description="Concise answer based only on the documents")
    uncertainty: Literal["low", "medium", "high"]
    source_ids: list[str] = Field(description="Document ids such as S1 that support the answer")


class InformationAgent(BaseAgent):
    def execute(self, ctx: AgentContext) -> AgentResult:
        hits = ctx.tools.call("document_search", query=ctx.instruction)
        if not hits:
            return AgentResult(agent_id=self.id, status="partial",
                               result={"answer": "No authorized information was found for this question.", "uncertainty": "high"},
                               warnings=["No authorized documents matched this request."])
        docs, label_map = format_documents(hits)
        out: InformationOutput = self.llm_json(
            ctx, InformationOutput,
            system="Answer the question in at most 5 sentences. If the documents do not contain the answer, say so and set uncertainty to high.",
            user=f"Question: {ctx.instruction}\n\nDocuments:\n{docs}",
        )
        valid = [s for s in out.source_ids if s in label_map]
        warnings = [] if valid else ["Answer has no valid source citation."]
        return AgentResult(
            agent_id=self.id,
            status="success" if valid else "partial",
            result={"answer": out.answer, "uncertainty": out.uncertainty},
            sources=[source_ref(label_map[s]) for s in valid],
            confidence={"low": 0.8, "medium": 0.5, "high": 0.2}[out.uncertainty] if valid else 0.1,
            warnings=warnings,
        )
