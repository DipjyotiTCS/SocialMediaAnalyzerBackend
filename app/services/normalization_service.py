from __future__ import annotations

from app.core.config_loader import (
    build_alias_map,
    get_intent_config,
    get_sentiment_config,
)


class NormalizationService:
    def __init__(self) -> None:
        self.intent_config = get_intent_config()
        self.sentiment_config = get_sentiment_config()
        self.intent_alias_map = build_alias_map(self.intent_config, "canonical_intents")
        self.sentiment_alias_map = build_alias_map(self.sentiment_config, "canonical_sentiments")

    def normalize_intent(self, raw: str | None) -> str | None:
        if not raw:
            return None
        return self.intent_alias_map.get(raw.strip().lower())

    def intent_label(self, intent_key: str | None) -> str | None:
        if not intent_key:
            return None
        payload = self.intent_config.get("canonical_intents", {}).get(intent_key)
        return payload.get("label") if payload else None

    def normalize_sentiment(self, raw: str | None) -> str | None:
        if not raw:
            return None
        key = self.sentiment_alias_map.get(raw.strip().lower())
        if not key:
            return None
        payload = self.sentiment_config.get("canonical_sentiments", {}).get(key)
        return payload.get("label") if payload else None

    @staticmethod
    def normalize_text(*parts: str | None) -> str:
        return "\n".join([str(part).strip() for part in parts if part and str(part).strip()])
