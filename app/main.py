"""Aegis AI MVP entry point: one modular-monolith process (ADR-002)."""
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.agents.registry import get_agent_registry
from app.api.routes import router
from app.core.config import get_settings
from app.core.context import request_id_var
from app.core.logging import setup_logging
from app.data.db import fail_interrupted_requests, init_db

setup_logging()
log = logging.getLogger("main")


def create_app() -> FastAPI:
    s = get_settings()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        init_db()
        interrupted = fail_interrupted_requests()
        if interrupted:
            log.warning("marked %d interrupted request(s) as failed", interrupted)
        get_agent_registry()
        log.info("Aegis AI started: provider=%s llm=%s embed=%s",
                 s.model_provider, s.llm["model"], s.embedding["model"])
        yield

    app = FastAPI(title=f"{s.app_name} MVP", version=s.version, lifespan=lifespan,
                  description="Offline enterprise multi-agent platform: orchestration, governance and human approval.")

    @app.middleware("http")
    async def correlation_id(request: Request, call_next):
        cid = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex[:12]
        request_id_var.set(cid)
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = cid
        return response

    app.include_router(router)
    return app


app = create_app()
