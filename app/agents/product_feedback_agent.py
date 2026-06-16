from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.config_loader import get_prompt_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, ProductFeedbackAgentOutput
from app.schemas.social_post import SocialPostInput


class ProductFeedbackAgent(BaseAgent):
    agent_name = "product_feedback_agent"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().knowledge_base_agent_model
        self.prompt_config = get_prompt_config()

    def run(self, post: SocialPostInput) -> AgentExecutionResult:
        payload = {
            "task": "Convert a routed product issue/enhancement social media post into structured product feedback.",
            "post": post.model_dump(),
            "allowed_queue": "Practical Guidance Product Feedback",
            "instructions": [
                "Identify feedback_theme, product_team_queue, recommended_action, confidence, rationale, and evidence.",
                "Do not invent product defects not present in the post.",
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get("product_feedback_agent", "You are a product feedback triage agent."),
            user_prompt=to_json_text(payload),
            output_schema=ProductFeedbackAgentOutput,
        )
        parsed = ProductFeedbackAgentOutput.model_validate(llm_output)
        output = {
            "feedback_theme": parsed.feedback_theme,
            "product_team_queue": parsed.product_team_queue,
            "recommended_action": parsed.recommended_action,
        }
        return self.result(
            output={"product_feedback": output, "product_feedback_plan": parsed.model_dump()},
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence,
            llm_used=True,
        )
