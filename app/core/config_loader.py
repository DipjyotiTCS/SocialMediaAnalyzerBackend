from __future__ import annotations

import os
from dotenv import load_dotenv
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parents[2]
APP_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = APP_DIR / "config"


class Settings(BaseModel):
    openai_api_key: str | None = None
    sqlite_db_path: str = Field(default="data/processed/social_media_agents.db")

    # FAISS/vector knowledge base settings
    kb_faiss_index_dir: str = Field(default="data/knowledge_base/faiss_index")
    openai_embedding_model: str = Field(default="text-embedding-3-small")
    kb_chunk_size: int = Field(default=900)
    kb_chunk_overlap: int = Field(default=150)
    kb_search_top_k: int = Field(default=5)

    # Logs the structured request sent to the LLM layer and the structured response received back.
    # Keep enabled while testing/debugging; disable in production if prompts may contain sensitive data.
    llm_log_request_response: bool = Field(default=True)
    llm_log_max_chars: int = Field(default=12000)

    intent_agent_model: str = "gpt-5.4-nano"
    sentiment_agent_model: str = "gpt-5.4-nano"
    routing_agent_model: str = "gpt-5.4-nano"
    knowledge_base_agent_model: str = "gpt-5.4-mini"
    service_request_agent_model: str = "gpt-5.4-nano"
    sales_notification_agent_model: str = "gpt-5.4-nano"
    upsell_crosssell_agent_model: str = "gpt-5.4-mini"
    presentation_agent_model: str = "gpt-5.4-mini"

    @property
    def resolved_db_path(self) -> Path:
        path = Path(self.sqlite_db_path)
        if path.is_absolute():
            return path
        return BASE_DIR / path

    @property
    def resolved_kb_faiss_index_dir(self) -> Path:
        path = Path(self.kb_faiss_index_dir)
        if path.is_absolute():
            return path
        return BASE_DIR / path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(BASE_DIR / ".env", override=False)
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        sqlite_db_path=os.getenv("SQLITE_DB_PATH", "data/processed/social_media_agents.db"),
        kb_faiss_index_dir=os.getenv("KB_FAISS_INDEX_DIR", "data/knowledge_base/faiss_index"),
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        kb_chunk_size=int(os.getenv("KB_CHUNK_SIZE", "900")),
        kb_chunk_overlap=int(os.getenv("KB_CHUNK_OVERLAP", "150")),
        kb_search_top_k=int(os.getenv("KB_SEARCH_TOP_K", "5")),
        llm_log_request_response=_env_bool("LLM_LOG_REQUEST_RESPONSE", True),
        llm_log_max_chars=int(os.getenv("LLM_LOG_MAX_CHARS", "12000")),
        intent_agent_model=os.getenv("INTENT_AGENT_MODEL", "gpt-5.4-nano"),
        sentiment_agent_model=os.getenv("SENTIMENT_AGENT_MODEL", "gpt-5.4-nano"),
        routing_agent_model=os.getenv("ROUTING_AGENT_MODEL", "gpt-5.4-nano"),
        knowledge_base_agent_model=os.getenv("KNOWLEDGE_BASE_AGENT_MODEL", "gpt-5.4-mini"),
        service_request_agent_model=os.getenv("SERVICE_REQUEST_AGENT_MODEL", "gpt-5.4-nano"),
        sales_notification_agent_model=os.getenv("SALES_NOTIFICATION_AGENT_MODEL", "gpt-5.4-nano"),
        upsell_crosssell_agent_model=os.getenv("UPSELL_CROSSSELL_AGENT_MODEL", "gpt-5.4-mini"),
        presentation_agent_model=os.getenv("PRESENTATION_AGENT_MODEL", "gpt-5.4-mini"),
    )


@lru_cache(maxsize=16)
def load_yaml_config(file_name: str) -> dict[str, Any]:
    path = CONFIG_DIR / file_name
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def build_alias_map(config: dict[str, Any], root_key: str) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for canonical_key, payload in config.get(root_key, {}).items():
        alias_map[canonical_key.lower()] = canonical_key
        label = payload.get("label")
        if label:
            alias_map[str(label).strip().lower()] = canonical_key
        for alias in payload.get("aliases", []):
            alias_map[str(alias).strip().lower()] = canonical_key
    return alias_map


def get_intent_config() -> dict[str, Any]:
    return load_yaml_config("intent_categories.yaml")


def get_sentiment_config() -> dict[str, Any]:
    return load_yaml_config("sentiment_categories.yaml")


def get_routing_config() -> dict[str, Any]:
    return load_yaml_config("routing_rules.yaml")


def get_prompt_config() -> dict[str, Any]:
    return load_yaml_config("prompt_templates.yaml")
