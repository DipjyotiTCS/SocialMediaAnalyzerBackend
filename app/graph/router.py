from __future__ import annotations

from app.agents.routing_agent import RoutingAgent
from app.schemas.agent_outputs import AgentExecutionResult


def route_agents(intent_result: dict, sentiment_result: dict, object_creation_decision: dict | None = None) -> AgentExecutionResult:
    intent_key = intent_result.get("intent_key") or "customer_query_about_product"
    sentiment = sentiment_result.get("sentiment") or "Neutral"
    return RoutingAgent().run(
        intent_key=intent_key,
        sentiment=sentiment,
        object_creation_decision=object_creation_decision or {},
    )
