from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.config_loader import get_prompt_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, LeadCaptureAgentOutput
from app.schemas.social_post import SocialPostInput
from app.services.dummy_crm_service import DummyCRMService


class LeadCaptureAgent(BaseAgent):
    agent_name = "lead_capture_agent"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().sales_notification_agent_model
        self.crm = DummyCRMService()
        self.prompt_config = get_prompt_config()

    def run(self, post: SocialPostInput) -> AgentExecutionResult:
        payload = {
            "task": "Plan lead capture for a routed early-stage social media lead.",
            "post": post.model_dump(),
            "instructions": [
                "Identify lead_stage, recommended_action, summary, confidence, rationale, and evidence.",
                "Do not invent customer identity beyond the supplied metadata.",
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get("lead_capture_agent", "You are a lead capture agent."),
            user_prompt=to_json_text(payload),
            output_schema=LeadCaptureAgentOutput,
        )
        parsed = LeadCaptureAgentOutput.model_validate(llm_output)
        lead = self.crm.create_lead_capture(
            post_id=post.post_id,
            lead_score=post.lead_score,
            summary=parsed.summary,
        )
        lead["lead_stage"] = parsed.lead_stage
        lead["recommended_action"] = parsed.recommended_action
        return self.result(
            output={"lead_capture": lead, "lead_capture_plan": parsed.model_dump()},
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence,
            llm_used=True,
        )
