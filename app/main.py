from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_config import router as config_router
from app.api.routes_knowledge_base import router as knowledge_base_router
from app.api.routes_process import router as process_router
from app.api.routes_posts import router as posts_router
from app.api.routes_results import router as results_router
from app.core.config_loader import get_settings
from app.core.logging_config import configure_logging

configure_logging()

app = FastAPI(
    title="Social Media Agentic Feedback Solution",
    description="FastAPI + LangGraph agentic workflow for social media intent, sentiment, routing, response generation, and FAISS-backed knowledge-base retrieval.",
    version="1.1.0",
)

# Global open CORS: any external browser-based system may call any API in this app.
# Credentials are intentionally disabled because wildcard origins and credentialed requests are incompatible.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=3600,
)

app.include_router(process_router)
app.include_router(posts_router)
app.include_router(results_router)
app.include_router(config_router)
app.include_router(knowledge_base_router)


@app.get("/health")
def health():
    settings = get_settings()
    return {
        "status": "ok",
        "default_models": {
            "intent": settings.intent_agent_model,
            "sentiment": settings.sentiment_agent_model,
            "presentation": settings.presentation_agent_model,
        },
        "openai_api_key_configured": bool(settings.openai_api_key),
        "cors": {
            "allow_origins": ["*"],
            "allow_methods": ["*"],
            "allow_headers": ["*"],
            "allow_credentials": False,
        },
        "knowledge_base": {
            "type": "faiss",
            "index_dir": str(settings.resolved_kb_faiss_index_dir),
            "embedding_model": settings.openai_embedding_model,
            "search_top_k": settings.kb_search_top_k,
        },
    }
