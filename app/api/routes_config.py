from __future__ import annotations

from fastapi import APIRouter

from app.core.config_loader import get_intent_config, get_routing_config, get_sentiment_config, get_settings

router = APIRouter(prefix="/api/config", tags=["configuration"])


@router.get("/intents")
def get_intents():
    return get_intent_config()


@router.get("/sentiments")
def get_sentiments():
    return get_sentiment_config()


@router.get("/routing-rules")
def get_routing_rules():
    return get_routing_config()


@router.get("/models")
def get_model_config():
    settings = get_settings()
    return {
        "openai_api_key_configured": bool(settings.openai_api_key),
        "llm_log_request_response": settings.llm_log_request_response,
        "llm_log_max_chars": settings.llm_log_max_chars,
        "intent_agent_model": settings.intent_agent_model,
        "sentiment_agent_model": settings.sentiment_agent_model,
        "routing_agent_model": settings.routing_agent_model,
        "knowledge_base_agent_model": settings.knowledge_base_agent_model,
        "service_request_agent_model": settings.service_request_agent_model,
        "sales_notification_agent_model": settings.sales_notification_agent_model,
        "upsell_crosssell_agent_model": settings.upsell_crosssell_agent_model,
        "presentation_agent_model": settings.presentation_agent_model,
        "knowledge_base": {
            "type": "faiss",
            "index_dir": str(settings.resolved_kb_faiss_index_dir),
            "embedding_model": settings.openai_embedding_model,
            "chunk_size": settings.kb_chunk_size,
            "chunk_overlap": settings.kb_chunk_overlap,
            "search_top_k": settings.kb_search_top_k,
        },
    }
