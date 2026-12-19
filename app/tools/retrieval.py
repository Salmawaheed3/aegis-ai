"""Enterprise retrieval tool: semantic search restricted to the caller's effective clearance."""
from __future__ import annotations

from typing import Any

from app.core.config import get_settings
from app.data.vector_store import get_vector_store
from app.models.gateway import get_gateway
from app.tools.registry import Tool


def search_documents(*, context: dict[str, Any], query: str, top_k: int | None = None) -> list[dict]:
    s = get_settings()
    clearance = context["clearance"]                       # set by orchestrator from user + agent scope
    vector = get_gateway().embed([query], caller="retrieval")[0]
    hits = get_vector_store().search(vector, max_rank=s.clearance_rank(clearance), top_k=top_k or s.retrieval["top_k"])
    return hits


retrieval_tool = Tool(
    name="document_search",
    description="Semantic search over approved enterprise documents, filtered by clearance.",
    func=search_documents,
)
