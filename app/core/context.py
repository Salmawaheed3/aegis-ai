"""Request-scoped context (correlation ID, actor) propagated via contextvars,
so every layer can emit audit events tied to the same request without passing IDs everywhere."""
from contextvars import ContextVar

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
actor_var: ContextVar[str] = ContextVar("actor", default="system")
