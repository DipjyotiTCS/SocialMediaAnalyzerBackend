from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.config_loader import get_prompt_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, UpsellCrosssellAgentOutput
from app.schemas.social_post import SocialPostInput


class UpsellCrosssellAgent(BaseAgent):
    agent_name = "upsell_crosssell_agent"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().upsell_crosssell_agent_model
        self.prompt_config = get_prompt_config()

    def run(self, post: SocialPostInput) -> AgentExecutionResult:
        payload = {
            "task": "Assess upsell/cross-sell opportunity for an existing or likely customer social media post.",
            "post": post.model_dump(),
            "known_complementary_products": [
                {"name": "Lex Machina", "use_case": "litigation analytics and case strategy"},
                {"name": "Nexis Dossier", "use_case": "investigations, due diligence, and third-party risk"},
            ],
            "instructions": [
                "Recommend a complementary product only if the post supports it.",
                "Return recommended_product, use_case, recommended_action, confidence, rationale, and evidence.",
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get("upsell_crosssell_agent", "You are an upsell and cross-sell opportunity agent."),
            user_prompt=to_json_text(payload),
            output_schema=UpsellCrosssellAgentOutput,
        )
        parsed = UpsellCrosssellAgentOutput.model_validate(llm_output)
        output = {
            "recommended_product": parsed.recommended_product,
            "use_case": parsed.use_case,
            "recommended_action": parsed.recommended_action,
        }
        return self.result(
            output={"upsell_crosssell": output, "upsell_crosssell_plan": parsed.model_dump()},
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence,
            llm_used=True,
        )
