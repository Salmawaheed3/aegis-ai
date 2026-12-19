"""Policy decisions: request validation, protected-action detection, data-scope checks."""
from __future__ import annotations

import re

from app.core.config import get_settings
from app.core.errors import ValidationFailed


def validate_request(query: str) -> str:
    pol = get_settings().policies["request"]
    q = (query or "").strip()
    if not q:
        raise ValidationFailed("query is empty")
    if len(q) > pol["max_query_chars"]:
        raise ValidationFailed(f"query exceeds {pol['max_query_chars']} characters")
    for pattern in pol.get("blocked_patterns", []):
        if re.search(pattern, q, re.IGNORECASE):
            raise ValidationFailed("query matches a blocked pattern")
    return q


def detect_protected_action(query: str, planner_suggestion: str | None = None) -> str | None:
    """Deterministic keyword policy OR planner suggestion. The policy decides; the model cannot opt out."""
    actions = get_settings().policies["protected_actions"]
    lowered = query.lower()
    for name, spec in actions.items():
        if any(t in lowered for t in spec["triggers"]):
            return name
    if planner_suggestion in actions:
        return planner_suggestion
    return None


def effective_clearance(user_clearance: str, agent_scope: str) -> str:
    """An agent sees at most min(user clearance, agent data scope): least privilege on both sides."""
    s = get_settings()
    return user_clearance if s.clearance_rank(user_clearance) <= s.clearance_rank(agent_scope) else agent_scope
