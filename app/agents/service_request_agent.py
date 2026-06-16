from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.config_loader import get_prompt_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, ServiceRequestAgentOutput
from app.schemas.social_post import SocialPostInput
from app.services.dummy_service_request_service import DummyServiceRequestService


class ServiceRequestAgent(BaseAgent):
    agent_name = "service_request_agent"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().service_request_agent_model
        self.service = DummyServiceRequestService()
        self.prompt_config = get_prompt_config()

    def run(self, post: SocialPostInput, sentiment_result: dict | None = None) -> AgentExecutionResult:
        sentiment_result = sentiment_result or {}
        payload = {
            "task": "Plan a service request for a routed social media service/support issue.",
            "post": post.model_dump(),
            "sentiment_result": sentiment_result,
            "instructions": [
                "Identify issue_type, priority, and summary from the post and sentiment context.",
                "Priority must be Low, Medium, or High.",
                "Return confidence_score, rationale, and evidence.",
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get("service_request_agent", "You are a customer service request generation agent."),
            user_prompt=to_json_text(payload),
            output_schema=ServiceRequestAgentOutput,
        )
        parsed = ServiceRequestAgentOutput.model_validate(llm_output)
        service_request = self.service.create_service_request(
            post_id=post.post_id,
            issue_type=parsed.issue_type,
            priority=parsed.priority,
            summary=parsed.summary,
        )
        return self.result(
            output={"service_request": service_request, "service_request_plan": parsed.model_dump()},
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence,
            llm_used=True,
        )
