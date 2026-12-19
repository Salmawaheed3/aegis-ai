"""Research Agent: search approved knowledge sources and collect grounded evidence."""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.agents.base import AgentContext, AgentResult, BaseAgent, format_documents, source_ref


class Finding(BaseModel):
    statement: str = Field(description="One factual finding supported by the documents")
    source_ids: list[str] = Field(description="Document ids such as S1, S2 that support the finding")


class ResearchOutput(BaseModel):
    summary: str = Field(description="2-3 sentence summary of the evidence")
    findings: list[Finding]
    gaps: list[str] = Field(description="Information that was asked for but not found in the documents")


class ResearchAgent(BaseAgent):
    def execute(self, ctx: AgentContext) -> AgentResult:
        hits = ctx.tools.call("document_search", query=ctx.instruction)
        if not hits:
            return AgentResult(agent_id=self.id, status="partial", result={"summary": "", "findings": [], "gaps": [ctx.instruction]},
                               warnings=["No authorized documents matched this request."])

        docs, label_map = format_documents(hits)
        out: ResearchOutput = self.llm_json(
            ctx, ResearchOutput,
            system="Extract the key findings relevant to the task. Every finding must cite the supporting document ids. Maximum 6 findings.",
            user=f"Task: {ctx.instruction}\n\nDocuments:\n{docs}",
        )

        # Grounding check: keep only findings whose citations point to retrieved documents.
        grounded, warnings, used = [], [], set()
        for f in out.findings:
            valid = [s for s in f.source_ids if s in label_map]
            if not valid:
                warnings.append(f"Dropped unsupported finding: {f.statement[:80]}")
                continue
            used.update(valid)
            grounded.append({"statement": f.statement, "sources": [label_map[s]["doc_id"] for s in valid]})

        sources = [source_ref(label_map[s]) for s in sorted(used)]
        avg_score = sum(label_map[s]["score"] for s in used) / len(used) if used else 0.0
        ratio = len(grounded) / len(out.findings) if out.findings else 0.0
        return AgentResult(
            agent_id=self.id,
            status="success" if grounded else "partial",
            result={"summary": out.summary, "findings": grounded, "gaps": out.gaps},
            sources=sources,
            confidence=round(avg_score * ratio, 2),
            warnings=warnings + ([] if grounded else ["No grounded findings."]),
        )
