from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.config_loader import get_prompt_config, get_routing_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, RoutingAgentOutput


BUSINESS_OBJECT_AGENTS = {
    "lead_capture_agent",
    "service_request_agent",
    "sales_notification_agent",
    "upsell_crosssell_agent",
    "product_feedback_agent",
}


class RoutingAgent(BaseAgent):
    agent_name = "routing_agent"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().routing_agent_model
        self.routing_config = get_routing_config().get("routing_rules", {})
        self.prompt_config = get_prompt_config()

    def run(
        self,
        intent_key: str,
        sentiment: str,
        *,
        object_creation_decision: dict | None = None,
    ) -> AgentExecutionResult:
        object_creation_decision = object_creation_decision or {}
        sentiment_key = sentiment.lower()
        configured_routes = self.routing_config.get(intent_key, {}).get(sentiment_key)
        fallback_routes = ["knowledge_base_agent", "presentation_agent"]
        object_routes = self._routes_from_object_decision(object_creation_decision)
        # Business-object agents are controlled by the analysis-stage object
        # decision, not by the broad intent/sentiment YAML route. The YAML still
        # contributes non-object flow agents such as knowledge_base_agent and
        # presentation_agent.
        configured_non_object_routes = [
            route for route in list(configured_routes or fallback_routes) if route not in BUSINESS_OBJECT_AGENTS
        ]
        route_candidates = configured_non_object_routes + object_routes
        allowed_routes = self._ensure_mandatory_routes(
            route_candidates,
            intent_key=intent_key,
            object_creation_decision=object_creation_decision,
        )
        payload = {
            "task": "Select downstream agents for the already-classified intent, sentiment, and business-object creation decision.",
            "intent_key": intent_key,
            "sentiment": sentiment,
            "object_creation_decision": object_creation_decision,
            "configured_routing_rules": self.routing_config,
            "allowed_routes": allowed_routes,
            "mandatory_routing_rules": [
                "Always include knowledge_base_agent so product/support context is retrieved from FAISS for every flow.",
                "Always include presentation_agent as the final response generation agent.",
                "Business object agents must come from object_creation_decision, not directly from the primary intent label.",
                "If object_creation_decision.should_create_sales_notification is true, include sales_notification_agent.",
                "If object_creation_decision.should_create_service_request is true, include service_request_agent.",
                "If object_creation_decision.should_create_product_feedback is true, include product_feedback_agent.",
                "If object_creation_decision.should_capture_lead is true, include lead_capture_agent.",
                "If object_creation_decision.should_create_upsell_crosssell is true, include upsell_crosssell_agent.",
                "Do not create lead/sales/service/product-feedback agents when the corresponding object_creation_decision boolean is false.",
            ],
            "instructions": [
                "Select only agents from allowed_routes.",
                "Apply all mandatory_routing_rules exactly.",
                "Do not suppress a business-object agent only because sentiment is Neutral or urgency is Low.",
                "Return confidence_score, rationale, and routing evidence.",
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get("routing_agent", "You are a routing agent for a LangGraph social media workflow."),
            user_prompt=to_json_text(payload),
            output_schema=RoutingAgentOutput,
        )
        parsed = RoutingAgentOutput.model_validate(llm_output)
        selected = [agent for agent in parsed.selected_agents if agent in allowed_routes]
        if not selected:
            selected = allowed_routes
        selected = self._ensure_mandatory_routes(
            selected,
            intent_key=intent_key,
            object_creation_decision=object_creation_decision,
        )
        return self.result(
            output={
                "selected_agents": selected,
                "intent_key": intent_key,
                "sentiment": sentiment,
                "object_creation_decision": object_creation_decision,
            },
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence or [f"intent_key={intent_key}", f"sentiment={sentiment}", f"routes={selected}"],
            llm_used=True,
        )

    @classmethod
    def _ensure_mandatory_routes(
        cls,
        routes: list[str],
        *,
        intent_key: str | None = None,
        object_creation_decision: dict | None = None,
    ) -> list[str]:
        ordered: list[str] = []
        object_creation_decision = object_creation_decision or {}

        def add(agent_name: str) -> None:
            if agent_name and agent_name not in ordered:
                ordered.append(agent_name)

        add("knowledge_base_agent")
        for route in routes or []:
            if route != "presentation_agent":
                add(route)
        for route in cls._routes_from_object_decision(object_creation_decision):
            add(route)
        add("presentation_agent")
        return ordered

    @staticmethod
    def _routes_from_object_decision(object_creation_decision: dict | None) -> list[str]:
        decision = object_creation_decision or {}
        routes: list[str] = []

        def add(agent_name: str) -> None:
            if agent_name and agent_name not in routes:
                routes.append(agent_name)

        if decision.get("should_capture_lead"):
            add("lead_capture_agent")
        if decision.get("should_create_sales_notification"):
            add("sales_notification_agent")
        if decision.get("should_create_service_request"):
            add("service_request_agent")
        if decision.get("should_create_upsell_crosssell") or decision.get("opportunity_type") == "upsell_crosssell":
            add("upsell_crosssell_agent")
        if decision.get("should_create_product_feedback"):
            add("product_feedback_agent")
        return routes
