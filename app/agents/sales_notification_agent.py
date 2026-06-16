from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.config_loader import get_prompt_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, SalesNotificationAgentOutput
from app.schemas.social_post import SocialPostInput
from app.services.dummy_crm_service import DummyCRMService


class SalesNotificationAgent(BaseAgent):
    agent_name = "sales_notification_agent"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().sales_notification_agent_model
        self.crm = DummyCRMService()
        self.prompt_config = get_prompt_config()

    def run(self, post: SocialPostInput) -> AgentExecutionResult:
        payload = {
            "task": "Plan a sales notification for a routed sales or buying-intent social media post.",
            "post": post.model_dump(),
            "instructions": [
                "Assess sales priority, sales team, recommended action, summary, confidence, rationale, and evidence.",
                "Priority must be Low, Medium, or High.",
                "Do not invent customer contact details.",
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get("sales_notification_agent", "You are a sales notification agent."),
            user_prompt=to_json_text(payload),
            output_schema=SalesNotificationAgentOutput,
        )
        parsed = SalesNotificationAgentOutput.model_validate(llm_output)
        notification = self.crm.create_sales_notification(
            post_id=post.post_id,
            lead_score=post.lead_score,
            summary=parsed.summary,
        )
        notification["sales_team"] = parsed.sales_team
        notification["priority"] = parsed.priority
        notification["recommended_action"] = parsed.recommended_action
        return self.result(
            output={"sales_notification": notification, "sales_notification_plan": parsed.model_dump()},
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence,
            llm_used=True,
        )
