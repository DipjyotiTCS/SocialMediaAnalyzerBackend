from __future__ import annotations

from typing import Any, TypedDict

from app.schemas.agent_outputs import AgentExecutionResult, FinalConfidence
from app.schemas.social_post import SocialPostInput


class SocialAgentState(TypedDict, total=False):
    input: SocialPostInput
    source_type: str
    batch_id: str | None
    normalized_text: str
    intent_result: dict[str, Any]
    sentiment_result: dict[str, Any]
    object_creation_decision: dict[str, Any]
    selected_agents: list[str]
    agent_results: list[AgentExecutionResult]
    final_confidence: FinalConfidence
    final_response: dict[str, Any]
    errors: list[str]
