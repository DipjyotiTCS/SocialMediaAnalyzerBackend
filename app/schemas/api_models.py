from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.agent_outputs import AgentExecutionResult, FinalConfidence
from app.schemas.social_post import SocialPostInput


class ProcessSingleRequest(SocialPostInput):
    pass


class ProcessResponse(BaseModel):
    status: str
    post_id: str | None
    source_type: str
    batch_id: str | None = None
    intent: dict[str, Any]
    sentiment: dict[str, Any]
    business_object_decision: dict[str, Any] = Field(default_factory=dict)
    selected_agents: list[str]
    agent_results: list[AgentExecutionResult]
    final_confidence: FinalConfidence
    final_response: dict[str, Any]
    errors: list[str] = Field(default_factory=list)


class BatchResponse(BaseModel):
    status: str
    batch_id: str
    total_records: int
    successful: int
    failed: int
    results_url: str
    failures: list[dict[str, Any]] = Field(default_factory=list)


class TopSocialPostsResponse(BaseModel):
    status: str
    limit: int
    total_records: int
    records: list[dict[str, Any]] = Field(default_factory=list)


class StoreSocialPostRequest(SocialPostInput):
    source_type: str = Field(default="api", min_length=1)
    batch_id: str | None = None


class StoreSocialPostResponse(BaseModel):
    status: str
    message: str
    record: dict[str, Any]

