from __future__ import annotations

from typing import Any

from app.agents.base import BaseAgent
from app.core.config_loader import get_prompt_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, KnowledgeBaseAgentOutput
from app.schemas.social_post import SocialPostInput
from app.services.knowledge_base_service import KnowledgeBaseService


class KnowledgeBaseAgent(BaseAgent):
    agent_name = "knowledge_base_agent"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().knowledge_base_agent_model
        self.kb = KnowledgeBaseService()
        self.prompt_config = get_prompt_config()

    def run(
        self,
        post: SocialPostInput,
        *,
        intent_result: dict[str, Any] | None = None,
        sentiment_result: dict[str, Any] | None = None,
    ) -> AgentExecutionResult:
        metadata = self._metadata_for_retrieval(post, intent_result or {}, sentiment_result or {})
        kb_results = self.kb.search(post.combined_text, metadata=metadata, limit=get_settings().kb_search_top_k)
        payload = {
            "task": "Assess retrieved FAISS knowledge-base chunks for this social post and summarize useful support context.",
            "post": post.model_dump(),
            "identified_metadata": metadata,
            "retrieval_source": "local_faiss_vector_database",
            "kb_results": kb_results,
            "instructions": [
                "Use only the provided kb_results retrieved from FAISS.",
                "Do not invent product capabilities, prices, support commitments, or refund policies.",
                "If kb_results is empty, clearly state that no relevant knowledge-base context was available.",
                "Return answer_summary, relevant_titles, confidence_score, rationale, and evidence.",
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get("knowledge_base_agent", "You are a knowledge base relevance agent."),
            user_prompt=to_json_text(payload),
            output_schema=KnowledgeBaseAgentOutput,
        )
        parsed = KnowledgeBaseAgentOutput.model_validate(llm_output)
        return self.result(
            output={
                "retrieval_source": "local_faiss_vector_database",
                "identified_metadata": metadata,
                "kb_results": kb_results,
                "answer_summary": parsed.answer_summary,
                "relevant_titles": parsed.relevant_titles,
            },
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence or parsed.relevant_titles,
            llm_used=True,
        )

    @staticmethod
    def _metadata_for_retrieval(
        post: SocialPostInput,
        intent_result: dict[str, Any],
        sentiment_result: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "intent_key": intent_result.get("intent_key"),
            "intent_label": intent_result.get("intent_label"),
            "sentiment": sentiment_result.get("sentiment"),
            "urgency": sentiment_result.get("urgency"),
            "platform": post.platform,
            "user_type": post.user_type,
            "mention": post.mention,
            "hashtags": post.hashtags,
            "lead_score": post.lead_score,
        }
