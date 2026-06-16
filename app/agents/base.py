from __future__ import annotations

from typing import Type

from pydantic import BaseModel

from app.core.llm_factory import LLMCallError, LLMFactory
from app.schemas.agent_outputs import AgentExecutionResult


class BaseAgent:
    agent_name: str = "base_agent"
    model_name: str | None = None

    def __init__(self) -> None:
        self.llm_factory = LLMFactory()

    def invoke_llm(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: Type[BaseModel],
    ) -> BaseModel:
        if not self.model_name:
            raise LLMCallError(f"No model configured for {self.agent_name}")
        return self.llm_factory.invoke_structured(
            model_name=self.model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            output_schema=output_schema,
        )

    def result(
        self,
        *,
        status: str = "completed",
        output: dict | None = None,
        confidence_score: float = 0.0,
        rationale: str = "",
        evidence: list[str] | None = None,
        llm_used: bool = True,
    ) -> AgentExecutionResult:
        return AgentExecutionResult(
            agent_name=self.agent_name,
            status=status,  # type: ignore[arg-type]
            output=output or {},
            confidence_score=max(0.0, min(1.0, float(confidence_score))),
            rationale=rationale,
            evidence=evidence or [],
            model_name=self.model_name,
            llm_used=llm_used,
        )
