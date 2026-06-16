from __future__ import annotations

import logging
from typing import Any

from app.agents.business_object_decision_agent import BusinessObjectDecisionAgent
from app.agents.intent_agent import IntentAgent
from app.agents.knowledge_base_agent import KnowledgeBaseAgent
from app.agents.lead_capture_agent import LeadCaptureAgent
from app.agents.presentation_agent import PresentationAgent
from app.agents.product_feedback_agent import ProductFeedbackAgent
from app.agents.sales_notification_agent import SalesNotificationAgent
from app.agents.sentiment_agent import SentimentAgent
from app.agents.service_request_agent import ServiceRequestAgent
from app.agents.upsell_crosssell_agent import UpsellCrosssellAgent
from app.graph.router import route_agents
from app.graph.state import SocialAgentState
from app.schemas.agent_outputs import AgentExecutionResult
from app.schemas.api_models import ProcessResponse
from app.schemas.social_post import SocialPostInput
from app.services.normalization_service import NormalizationService
from app.services.result_store import ResultStore

logger = logging.getLogger(__name__)


class SocialMediaAgentWorkflow:
    """Runs the social media agent flow.

    The project depends on LangGraph in requirements. This class is intentionally a thin orchestration
    façade so the application can also run in local mock/test environments where LangGraph is not yet
    installed. Agent state and routing follow the same LangGraph state-node-edge pattern.
    """

    def __init__(self, store: ResultStore | None = None) -> None:
        self.normalizer = NormalizationService()
        self.store = store or ResultStore()
        self.intent_agent = IntentAgent()
        self.sentiment_agent = SentimentAgent()
        self.business_object_decision_agent = BusinessObjectDecisionAgent()
        self.kb_agent = KnowledgeBaseAgent()
        self.service_request_agent = ServiceRequestAgent()
        self.sales_notification_agent = SalesNotificationAgent()
        self.lead_capture_agent = LeadCaptureAgent()
        self.upsell_crosssell_agent = UpsellCrosssellAgent()
        self.product_feedback_agent = ProductFeedbackAgent()
        self.presentation_agent = PresentationAgent()
        self.compiled_graph = self._build_langgraph_if_available()


    def _build_langgraph_if_available(self):
        try:
            from langgraph.graph import END, START, StateGraph
        except Exception:
            logger.info("LangGraph is not installed in this environment. Using local graph-compatible runner.")
            return None

        graph = StateGraph(SocialAgentState)
        graph.add_node("normalize_input", self._normalize_node_return)
        graph.add_node("analyze_intent_and_sentiment", self._analysis_node_return)
        graph.add_node("route_agents", self._routing_node_return)
        graph.add_node("run_downstream_agents", self._downstream_nodes_return)
        graph.add_node("presentation", self._presentation_node_return)

        graph.add_edge(START, "normalize_input")
        graph.add_edge("normalize_input", "analyze_intent_and_sentiment")
        graph.add_edge("analyze_intent_and_sentiment", "route_agents")
        graph.add_edge("route_agents", "run_downstream_agents")
        graph.add_edge("run_downstream_agents", "presentation")
        graph.add_edge("presentation", END)
        return graph.compile()

    def _normalize_node_return(self, state: SocialAgentState) -> SocialAgentState:
        self._normalize_node(state)
        return state

    def _analysis_node_return(self, state: SocialAgentState) -> SocialAgentState:
        self._analysis_node(state)
        return state

    def _routing_node_return(self, state: SocialAgentState) -> SocialAgentState:
        self._routing_node(state)
        return state

    def _downstream_nodes_return(self, state: SocialAgentState) -> SocialAgentState:
        self._downstream_nodes(state)
        return state

    def _presentation_node_return(self, state: SocialAgentState) -> SocialAgentState:
        self._presentation_node(state)
        return state

    def process(self, post: SocialPostInput, *, source_type: str = "api", batch_id: str | None = None) -> ProcessResponse:
        state: SocialAgentState = {
            "input": post,
            "source_type": source_type,
            "batch_id": batch_id,
            "agent_results": [],
            "errors": [],
        }
        if self.compiled_graph is not None:
            state = self.compiled_graph.invoke(state)
        else:
            self._normalize_node(state)
            self._analysis_node(state)
            self._routing_node(state)
            self._downstream_nodes(state)
            self._presentation_node(state)
        result = self._build_response(state)
        result_for_storage = result.model_dump()
        result_for_storage["input"] = post.model_dump()
        self.store.save_result(result_for_storage)
        return result

    def _normalize_node(self, state: SocialAgentState) -> None:
        post = state["input"]
        state["normalized_text"] = self.normalizer.normalize_text(post.post, post.comment, post.mention, post.hashtags)

    def _analysis_node(self, state: SocialAgentState) -> None:
        post = state["input"]
        agent_results = state["agent_results"]

        intent_result = self.intent_agent.run(post)
        sentiment_result = self.sentiment_agent.run(post)
        object_decision_result = self.business_object_decision_agent.run(
            post,
            intent_result=intent_result.output,
            sentiment_result=sentiment_result.output,
        )

        agent_results.extend([intent_result, sentiment_result, object_decision_result])
        state["intent_result"] = intent_result.output
        state["sentiment_result"] = sentiment_result.output
        state["object_creation_decision"] = object_decision_result.output

    def _routing_node(self, state: SocialAgentState) -> None:
        routing_result = route_agents(
            state["intent_result"],
            state["sentiment_result"],
            state.get("object_creation_decision", {}),
        )
        selected_agents = self._ensure_mandatory_agents(
            routing_result.output.get("selected_agents", []),
            intent_key=state.get("intent_result", {}).get("intent_key"),
            object_creation_decision=state.get("object_creation_decision", {}),
        )
        routing_result.output["selected_agents"] = selected_agents
        state["agent_results"].append(routing_result)
        state["selected_agents"] = selected_agents

    def _downstream_nodes(self, state: SocialAgentState) -> None:
        # The knowledge base agent must run for every flow. It gives the presentation layer
        # product/support context from FAISS even when the business route is sales, service,
        # lead capture, upsell/cross-sell, or product feedback. We enforce this here as a
        # final safety guard instead of depending only on prompt instructions or YAML rules.
        selected_list = self._ensure_mandatory_agents(
            state.get("selected_agents", []),
            intent_key=state.get("intent_result", {}).get("intent_key"),
            object_creation_decision=state.get("object_creation_decision", {}),
        )
        state["selected_agents"] = selected_list
        selected = set(selected_list)
        post = state["input"]
        sentiment = state.get("sentiment_result", {})
        agent_results = state["agent_results"]

        if "knowledge_base_agent" in selected:
            agent_results.append(
                self.kb_agent.run(
                    post,
                    intent_result=state.get("intent_result", {}),
                    sentiment_result=state.get("sentiment_result", {}),
                )
            )
        if "lead_capture_agent" in selected:
            agent_results.append(self.lead_capture_agent.run(post))
        if "service_request_agent" in selected:
            agent_results.append(self.service_request_agent.run(post, sentiment_result=sentiment))
        if "sales_notification_agent" in selected:
            agent_results.append(self.sales_notification_agent.run(post))
        if "upsell_crosssell_agent" in selected:
            agent_results.append(self.upsell_crosssell_agent.run(post))
        if "product_feedback_agent" in selected:
            agent_results.append(self.product_feedback_agent.run(post))

    @staticmethod
    def _ensure_mandatory_agents(
        selected_agents: list[str],
        *,
        intent_key: str | None = None,
        object_creation_decision: dict | None = None,
    ) -> list[str]:
        """Guarantee mandatory agents for every routed flow.

        The LLM routing agent may still decide ordering among the allowed routes, but
        the application contract is that knowledge_base_agent always runs before
        final response generation. Business-object creation is controlled by the
        analysis-stage object_creation_decision, not by the primary intent label.
        Duplicate entries are removed while preserving order.
        """
        ordered: list[str] = []
        object_creation_decision = object_creation_decision or {}

        def add(agent_name: str) -> None:
            if agent_name and agent_name not in ordered:
                ordered.append(agent_name)

        add("knowledge_base_agent")
        for agent in selected_agents or []:
            if agent != "presentation_agent":
                add(agent)
        # Business-object agents are controlled by the analysis-stage object
        # decision. The primary intent label can be close but still not precise
        # enough to decide whether an object should exist.
        if object_creation_decision.get("should_capture_lead"):
            add("lead_capture_agent")
        if object_creation_decision.get("should_create_sales_notification"):
            add("sales_notification_agent")
        if object_creation_decision.get("should_create_service_request"):
            add("service_request_agent")
        if object_creation_decision.get("should_create_upsell_crosssell") or object_creation_decision.get("opportunity_type") == "upsell_crosssell":
            add("upsell_crosssell_agent")
        if object_creation_decision.get("should_create_product_feedback"):
            add("product_feedback_agent")
        add("presentation_agent")
        return ordered

    def _presentation_node(self, state: SocialAgentState) -> None:
        post = state["input"]
        agent_results = state["agent_results"]
        final_confidence = self.presentation_agent.calculate_final_confidence(agent_results)
        presentation_result = self.presentation_agent.run(post, agent_results, final_confidence)
        agent_results.append(presentation_result)
        state["final_confidence"] = final_confidence
        state["final_response"] = presentation_result.output

    def _build_response(self, state: SocialAgentState) -> ProcessResponse:
        post = state["input"]
        intent_output = state.get("intent_result", {})
        sentiment_output = state.get("sentiment_result", {})
        agent_results = state.get("agent_results", [])
        final_confidence = state["final_confidence"]
        return ProcessResponse(
            status="completed" if not state.get("errors") else "completed_with_errors",
            post_id=post.post_id,
            source_type=state.get("source_type", "api"),
            batch_id=state.get("batch_id"),
            intent={
                "value": intent_output.get("intent_key"),
                "label": intent_output.get("intent_label"),
                "confidence_score": self._confidence(agent_results, "intent_agent"),
                "rationale": self._rationale(agent_results, "intent_agent"),
            },
            sentiment={
                "value": sentiment_output.get("sentiment"),
                "urgency": sentiment_output.get("urgency"),
                "confidence_score": self._confidence(agent_results, "sentiment_agent"),
                "rationale": self._rationale(agent_results, "sentiment_agent"),
            },
            business_object_decision=state.get("object_creation_decision", {}),
            selected_agents=state.get("selected_agents", []),
            agent_results=agent_results,
            final_confidence=final_confidence,
            final_response=state.get("final_response", {}),
            errors=state.get("errors", []),
        )

    @staticmethod
    def _confidence(results: list[AgentExecutionResult], agent_name: str) -> float:
        for result in results:
            if result.agent_name == agent_name:
                return result.confidence_score
        return 0.0

    @staticmethod
    def _rationale(results: list[AgentExecutionResult], agent_name: str) -> str:
        for result in results:
            if result.agent_name == agent_name:
                return result.rationale
        return ""
