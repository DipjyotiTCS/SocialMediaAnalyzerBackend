from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.config_loader import get_prompt_config, get_sentiment_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, SentimentAgentOutput
from app.schemas.social_post import SocialPostInput
from app.services.normalization_service import NormalizationService


class SentimentAgent(BaseAgent):
    agent_name = "sentiment_agent"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().sentiment_agent_model
        self.normalizer = NormalizationService()
        self.sentiment_config = get_sentiment_config()
        self.prompt_config = get_prompt_config()

    def run(self, post: SocialPostInput) -> AgentExecutionResult:
        payload = {
            "task": "Classify sentiment and urgency for an organization-tagged social media post.",
            "allowed_sentiments": self.sentiment_config,
            "allowed_urgency_values": ["Low", "Medium", "High"],
            "post": post.model_dump(),
            "instructions": [
                "Choose exactly one sentiment from Positive, Neutral, Negative.",
                "Choose urgency as Low, Medium, or High.",
                "Return confidence_score between 0 and 1.",
                "Return rationale and evidence phrases from post/comment/metadata.",
                "If a sample expected_sentiment is present, treat it as test metadata only; do not blindly copy it unless the text supports it.",
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get("sentiment_agent", "You are a sentiment analysis agent."),
            user_prompt=to_json_text(payload),
            output_schema=SentimentAgentOutput,
        )
        parsed = SentimentAgentOutput.model_validate(llm_output)
        sentiment = self.normalizer.normalize_sentiment(parsed.sentiment) or parsed.sentiment
        return self.result(
            output={"sentiment": sentiment, "urgency": parsed.urgency},
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence,
            llm_used=True,
        )
