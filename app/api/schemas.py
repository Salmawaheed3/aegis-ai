from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class RequestCreate(BaseModel):
    query: str = Field(min_length=1, max_length=2000,
                       examples=["Analyze the 2026 sales performance using the company documents, identify key trends, and prepare a management report with recommendations."])


class RequestAccepted(BaseModel):
    request_id: str
    status: str
    poll_url: str


class RequestView(BaseModel):
    id: str
    user_id: str
    query: str
    status: str
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str
    updated_at: str


class ApprovalDecision(BaseModel):
    decision: Literal["approved", "rejected"]
    comment: Optional[str] = Field(None, max_length=1000)
