from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.config_loader import get_prompt_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, FinalConfidence, PresentationAgentOutput
from app.schemas.social_post import SocialPostInput


class PresentationAgent(BaseAgent):
    agent_name = "presentation_agent"

    ACTIVE_AGENT_WEIGHTS = {
        "intent_agent": 0.30,
        "sentiment_agent": 0.20,
        "routing_agent": 0.05,
        "business_object_decision_agent": 0.10,
        "knowledge_base_agent": 0.20,
        "service_request_agent": 0.10,
        "sales_notification_agent": 0.10,
        "lead_capture_agent": 0.10,
        "upsell_crosssell_agent": 0.10,
        "product_feedback_agent": 0.10,
    }

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().presentation_agent_model
        self.prompt_config = get_prompt_config()

    def calculate_final_confidence(self, agent_results: list[AgentExecutionResult]) -> FinalConfidence:
        total_weight = 0.0
        weighted_score = 0.0
        rationale_parts: list[str] = []

        for result in agent_results:
            if result.status != "completed":
                continue
            if result.agent_name == self.agent_name:
                continue
            weight = self.ACTIVE_AGENT_WEIGHTS.get(result.agent_name, 0.05)
            weighted_score += result.confidence_score * weight
            total_weight += weight
            rationale_parts.append(
                f"{result.agent_name}={result.confidence_score:.2f}: {result.rationale}"
            )

        if total_weight == 0:
            return FinalConfidence(
                score=0.0,
                rationale="No completed upstream agent outputs were available to calculate final confidence.",
            )

        final_score = round(weighted_score / total_weight, 4)
        return FinalConfidence(
            score=final_score,
            rationale="Final confidence is a weighted aggregation of completed upstream agent confidence scores. " + " | ".join(rationale_parts),
        )

    def run(self, post: SocialPostInput, agent_results: list[AgentExecutionResult], final_confidence: FinalConfidence) -> AgentExecutionResult:
        intent = self._find_output(agent_results, "intent_agent")
        sentiment = self._find_output(agent_results, "sentiment_agent")
        created_objects = self._collect_created_objects(agent_results)
        payload = {
            "task": "Generate the final presentation response using the accumulated agent findings and final confidence.",
            "post": post.model_dump(),
            "intent": intent,
            "sentiment": sentiment,
            "agent_results": [result.model_dump() for result in agent_results],
            "created_objects": created_objects,
            "final_confidence": final_confidence.model_dump(),
            "instructions": [
                "Generate a concise public response suitable for the social media context.",
                "Generate an internal summary for business users.",
                "Generate a recommended action.",
                "Do not invent commitments, external links, customer identity, pricing, or timelines.",
                "Use the final_confidence value already calculated; do not recalculate it.",
                "Return confidence_score, rationale, and evidence for the presentation output.",
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get("presentation_agent", "You are the response presentation agent."),
            user_prompt=to_json_text(payload),
            output_schema=PresentationAgentOutput,
        )
        parsed = PresentationAgentOutput.model_validate(llm_output)
        output = {
            "public_response": parsed.public_response,
            "internal_summary": parsed.internal_summary,
            "recommended_action": parsed.recommended_action,
            "created_objects": created_objects,
            "final_confidence_used": final_confidence.model_dump(),
        }
        return self.result(
            output=output,
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence,
            llm_used=True,
        )

    @staticmethod
    def _find_output(agent_results: list[AgentExecutionResult], agent_name: str) -> dict:
        for result in agent_results:
            if result.agent_name == agent_name:
                return result.output
        return {}

    @staticmethod
    def _collect_created_objects(agent_results: list[AgentExecutionResult]) -> dict:
        created: dict = {}
        for result in agent_results:
            output = result.output
            if "service_request" in output:
                created["service_request_id"] = output["service_request"].get("service_request_id")
            if "sales_notification" in output:
                created["sales_notification_id"] = output["sales_notification"].get("notification_id")
            if "lead_capture" in output:
                created["lead_id"] = output["lead_capture"].get("lead_id")
            if "upsell_crosssell" in output:
                created["recommended_product"] = output["upsell_crosssell"].get("recommended_product")
            if "product_feedback" in output:
                created["product_feedback_theme"] = output["product_feedback"].get("feedback_theme")
        return created
