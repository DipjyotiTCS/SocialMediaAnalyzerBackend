from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


AgentStatus = Literal["completed", "skipped", "failed"]
AllowedAgentName = Literal[
    "lead_capture_agent",
    "knowledge_base_agent",
    "service_request_agent",
    "sales_notification_agent",
    "upsell_crosssell_agent",
    "product_feedback_agent",
    "presentation_agent",
]


class AgentExecutionResult(BaseModel):
    agent_name: str
    status: AgentStatus
    output: dict[str, Any] = Field(default_factory=dict)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale: str = ""
    evidence: list[str] = Field(default_factory=list)
    model_name: str | None = None
    llm_used: bool = False


class IntentAgentOutput(BaseModel):
    intent_key: str
    intent_label: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class SentimentAgentOutput(BaseModel):
    sentiment: Literal["Positive", "Neutral", "Negative"]
    urgency: Literal["Low", "Medium", "High"] = "Low"
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class BusinessObjectDecisionAgentOutput(BaseModel):
    """Structured object-creation decision used by routing.

    This schema intentionally separates the business-object decision from the
    primary intent label. The routing layer should not create CRM/support/product
    objects merely because an intent label looks close. It should create objects
    only when this analysis stage identifies the customer lifecycle, request type,
    and object policy clearly enough.
    """

    customer_lifecycle: Literal["prospect", "existing_customer", "unknown"] = "unknown"
    request_type: Literal[
        "no_action_needed",
        "general_product_information",
        "post_purchase_product_usage_support",
        "lead_generation",
        "new_sales_opportunity",
        "sales_enquiry",
        "upsell_crosssell",
        "service_issue",
        "product_issue",
        "mixed",
    ] = "general_product_information"
    should_capture_lead: bool = False
    should_create_sales_notification: bool = False
    should_create_service_request: bool = False
    should_create_product_feedback: bool = False
    should_create_upsell_crosssell: bool = False
    opportunity_type: Literal[
        "none",
        "lead_generation",
        "new_sales_opportunity",
        "sales_enquiry",
        "upsell_crosssell",
        "informational_support",
        "service_issue",
        "product_issue",
        "mixed",
    ] = "none"
    sales_reason: str = ""
    service_reason: str = ""
    product_feedback_reason: str = ""
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class RoutingAgentOutput(BaseModel):
    selected_agents: list[AllowedAgentName] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class KnowledgeBaseAgentOutput(BaseModel):
    answer_summary: str
    relevant_titles: list[str] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class ServiceRequestAgentOutput(BaseModel):
    issue_type: str
    priority: Literal["Low", "Medium", "High"]
    summary: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class SalesNotificationAgentOutput(BaseModel):
    priority: Literal["Low", "Medium", "High"]
    sales_team: str = "Enterprise Legal Sales"
    recommended_action: str
    summary: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class LeadCaptureAgentOutput(BaseModel):
    lead_stage: str
    recommended_action: str
    summary: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class UpsellCrosssellAgentOutput(BaseModel):
    recommended_product: str
    use_case: str
    recommended_action: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class ProductFeedbackAgentOutput(BaseModel):
    feedback_theme: str
    product_team_queue: str = "Practical Guidance Product Feedback"
    recommended_action: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class PresentationAgentOutput(BaseModel):
    public_response: str
    internal_summary: str
    recommended_action: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[str] = Field(default_factory=list)


class FinalConfidence(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    rationale: str
