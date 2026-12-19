from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status

from app.agents.registry import get_agent_registry
from app.api.deps import current_user, require
from app.api.schemas import ApprovalDecision, RequestAccepted, RequestCreate, RequestView
from app.core.config import get_settings
from app.core.errors import ValidationFailed
from app.data import db
from app.data.vector_store import get_vector_store
from app.governance import audit, policy
from app.governance.auth import User, user_by_id
from app.models.gateway import get_gateway
from app.orchestrator import service

router = APIRouter()


@router.get("/health", tags=["system"])
def health():
    s = get_settings()
    model = get_gateway().health()
    return {"status": "ok" if model["ready"] else "degraded", "version": s.version,
            "model": model, "indexed_chunks": get_vector_store().count(), "agents": get_agent_registry().ids()}


@router.get("/agents", tags=["system"])
def list_agents(user: User = Depends(current_user)):
    return [m.model_dump(exclude={"class_path"}) for m in get_agent_registry().manifests()]


@router.post("/requests", status_code=202, response_model=RequestAccepted, tags=["requests"])
def create_request(body: RequestCreate, background: BackgroundTasks, user: User = Depends(current_user)):
    require(user, "request:create")
    try:
        query = policy.validate_request(body.query)
    except ValidationFailed as e:
        audit.record("policy", "request_rejected", {"reason": str(e)}, actor=user.id)
        raise HTTPException(422, str(e))
    rid = service.submit(user, query)
    background.add_task(service.run, rid, user, query)   # long-running: async job + status polling
    return RequestAccepted(request_id=rid, status="queued", poll_url=f"/requests/{rid}")


@router.get("/requests", response_model=list[RequestView], tags=["requests"])
def list_requests(user: User = Depends(current_user)):
    return db.list_requests(None if user.can("request:read_all") else user.id)


@router.get("/requests/{request_id}", response_model=RequestView, tags=["requests"])
def get_request(request_id: str, user: User = Depends(current_user)):
    req = _visible_request(request_id, user)
    return req


@router.get("/approvals", tags=["approvals"])
def list_approvals(status_filter: str | None = "pending", user: User = Depends(current_user)):
    require(user, "approval:decide")
    return db.list_approvals(status_filter)


@router.post("/approvals/{request_id}", tags=["approvals"])
def decide(request_id: str, body: ApprovalDecision, background: BackgroundTasks, user: User = Depends(current_user)):
    require(user, "approval:decide")
    req = db.get_request(request_id)
    if not req:
        raise HTTPException(404, "request not found")
    approval = db.get_pending_approval(request_id)
    if not approval or req["status"] != "pending_approval":
        raise HTTPException(409, "request is not awaiting approval")
    if req["user_id"] == user.id:
        raise HTTPException(403, "separation of duties: requesters cannot approve their own requests")
    db.decide_approval(approval["id"], status=body.decision, reviewer_id=user.id, comment=body.comment)
    audit.record("governance", "approval_decided", {"approval_id": approval["id"], "decision": body.decision,
                                                    "action_version": approval["action_version"]},
                 request_id=request_id, actor=user.id)
    background.add_task(service.resume, request_id, approval["id"], body.decision, user, body.comment)
    return {"request_id": request_id, "approval_id": approval["id"], "decision": body.decision, "status": "resuming"}


@router.get("/audit/verify", tags=["audit"])
def verify_audit(user: User = Depends(current_user)):
    require(user, "audit:read")
    return audit.verify_chain()


@router.get("/audit/{request_id}", tags=["audit"])
def audit_trail(request_id: str, user: User = Depends(current_user)):
    require(user, "audit:read")
    return audit.events_for(request_id)


@router.post("/admin/ingest", tags=["admin"])
def ingest(user: User = Depends(current_user)):
    require(user, "admin:ingest")
    from app.data.ingest import ingest_all
    return ingest_all(reset=True)


def _visible_request(request_id: str, user: User) -> dict:
    req = db.get_request(request_id)
    if not req:
        raise HTTPException(404, "request not found")
    if req["user_id"] != user.id and not user.can("request:read_all"):
        raise HTTPException(404, "request not found")   # do not leak existence
    return req
