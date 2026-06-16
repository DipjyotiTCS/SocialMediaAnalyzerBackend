from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Type

from pydantic import BaseModel

from app.core.config_loader import get_settings

logger = logging.getLogger(__name__)


class LLMCallError(RuntimeError):
    pass


class LLMFactory:
    """Thin wrapper around LangChain/OpenAI structured calls.

    This version has no application mock mode. Every agent invocation goes through
    ChatOpenAI.with_structured_output using that agent's configured model.
    If OPENAI_API_KEY is missing or the external LLM call fails, the request fails
    loudly instead of silently returning a local response.
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    def invoke_structured(
        self,
        *,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        output_schema: Type[BaseModel],
    ) -> BaseModel:
        call_id = uuid.uuid4().hex[:12]
        self._log_llm_request(
            call_id=call_id,
            model_name=model_name,
            output_schema=output_schema,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        if not self.settings.openai_api_key:
            raise LLMCallError(
                "OPENAI_API_KEY is not configured. This build has no mock-mode fallback; "
                "set OPENAI_API_KEY before calling agent endpoints."
            )

        try:
            from langchain_openai import ChatOpenAI
        except Exception as exc:  # pragma: no cover - depends on optional install
            raise LLMCallError("langchain-openai is not installed. Run: pip install -r requirements.txt") from exc

        try:
            llm = ChatOpenAI(model=model_name, api_key=self.settings.openai_api_key, temperature=0)
            structured_llm = llm.with_structured_output(output_schema)
            response = structured_llm.invoke(
                [
                    ("system", system_prompt),
                    ("user", user_prompt),
                ]
            )
            self._log_llm_response(
                call_id=call_id,
                model_name=model_name,
                output_schema=output_schema,
                response=response,
            )
            return response
        except Exception as exc:  # pragma: no cover - external API path
            logger.exception("LLM call failed for model %s; call_id=%s", model_name, call_id)
            raise LLMCallError(str(exc)) from exc

    def _log_llm_request(
        self,
        *,
        call_id: str,
        model_name: str,
        output_schema: Type[BaseModel],
        system_prompt: str,
        user_prompt: str,
    ) -> None:
        if not self.settings.llm_log_request_response:
            return
        payload = {
            "call_id": call_id,
            "event": "llm_request",
            "model": model_name,
            "output_schema": output_schema.__name__,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        logger.info(
            "\n========== LLM REQUEST START ==========%s\n%s\n========== LLM REQUEST END ==========%s",
            f" call_id={call_id}",
            _format_for_console(payload, self.settings.llm_log_max_chars),
            f" call_id={call_id}",
        )

    def _log_llm_response(
        self,
        *,
        call_id: str,
        model_name: str,
        output_schema: Type[BaseModel],
        response: BaseModel,
    ) -> None:
        if not self.settings.llm_log_request_response:
            return
        payload = {
            "call_id": call_id,
            "event": "llm_response",
            "model": model_name,
            "output_schema": output_schema.__name__,
            "response": response.model_dump(),
        }
        logger.info(
            "\n========== LLM RESPONSE START ==========%s\n%s\n========== LLM RESPONSE END ==========%s",
            f" call_id={call_id}",
            _format_for_console(payload, self.settings.llm_log_max_chars),
            f" call_id={call_id}",
        )


def _format_for_console(payload: dict[str, Any], max_chars: int) -> str:
    formatted = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    if max_chars and max_chars > 0 and len(formatted) > max_chars:
        omitted = len(formatted) - max_chars
        return f"{formatted[:max_chars]}\n... <truncated {omitted} characters; set LLM_LOG_MAX_CHARS=0 for full output>"
    return formatted


def to_json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
