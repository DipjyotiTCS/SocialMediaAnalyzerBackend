from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.config_loader import get_intent_config, get_prompt_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, IntentAgentOutput
from app.schemas.social_post import SocialPostInput
from app.services.normalization_service import NormalizationService


class IntentAgent(BaseAgent):
    agent_name = "intent_agent"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().intent_agent_model
        self.normalizer = NormalizationService()
        self.intent_config = get_intent_config().get("canonical_intents", {})
        self.prompt_config = get_prompt_config()

    def run(self, post: SocialPostInput) -> AgentExecutionResult:
        payload = {
            "task": "Classify the social media post into exactly one configured canonical intent.",
            "allowed_intents": self.intent_config,
            "post": post.model_dump(),
            "instructions": [
                "Choose exactly one intent_key from allowed_intents.",
                "Do not invent categories.",
                "Return a confidence_score between 0 and 1.",
                "Return a concise rationale and evidence phrases from the post/comment/metadata.",
                "If a sample expected_category is present, treat it as test metadata only; do not blindly copy it unless the text supports it.",
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get("intent_agent", "You are an intent classification agent."),
            user_prompt=to_json_text(payload),
            output_schema=IntentAgentOutput,
        )
        parsed = IntentAgentOutput.model_validate(llm_output)
        intent_key = self.normalizer.normalize_intent(parsed.intent_key) or self.normalizer.normalize_intent(parsed.intent_label) or parsed.intent_key
        intent_label = self.normalizer.intent_label(intent_key) or parsed.intent_label or intent_key
        return self.result(
            output={"intent_key": intent_key, "intent_label": intent_label},
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence,
            llm_used=True,
        )
