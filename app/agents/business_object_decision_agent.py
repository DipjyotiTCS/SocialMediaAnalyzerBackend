from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.config_loader import get_prompt_config, get_settings
from app.core.llm_factory import to_json_text
from app.schemas.agent_outputs import AgentExecutionResult, BusinessObjectDecisionAgentOutput
from app.schemas.social_post import SocialPostInput


class BusinessObjectDecisionAgent(BaseAgent):
    """Decides which downstream business objects must be created.

    This agent intentionally runs after intent/sentiment classification and before
    routing. Its job is not to re-label the post. Its job is to determine the
    customer lifecycle, request type, and the exact business object policy:
    lead, sales notification, support/service request, product feedback, upsell /
    cross-sell, or no object.
    """

    agent_name = "business_object_decision_agent"

    def __init__(self) -> None:
        super().__init__()
        self.model_name = get_settings().routing_agent_model
        self.prompt_config = get_prompt_config()

    def run(
        self,
        post: SocialPostInput,
        *,
        intent_result: dict | None = None,
        sentiment_result: dict | None = None,
    ) -> AgentExecutionResult:
        intent_result = intent_result or {}
        sentiment_result = sentiment_result or {}
        payload = {
            "task": "Analyze the social post and decide which business objects must be created before routing.",
            "post": post.model_dump(),
            "intent_result": intent_result,
            "sentiment_result": sentiment_result,
            "required_analysis_outputs": {
                "customer_lifecycle": "prospect | existing_customer | unknown",
                "request_type": "Choose the closest request type: no_action_needed, general_product_information, post_purchase_product_usage_support, lead_generation, new_sales_opportunity, sales_enquiry, upsell_crosssell, service_issue, product_issue, or mixed.",
                "object_policy": "Set the should_* booleans. These booleans are the source of truth for routing object-creation agents.",
            },
            "object_creation_options": {
                "should_capture_lead": "True only for a prospect or unknown user with early-stage interest that needs lead capture. Do not create a lead for an existing customer already using/licensed for the product.",
                "should_create_sales_notification": "True when sales should follow up for buying intent, evaluation, procurement, demo, pricing, implementation, product-fit, expansion, renewal, upgrade, or cross-sell interest. Do not create sales for post-purchase how-to/product-usage questions about a product the user already bought unless the post also asks to expand, upgrade, add seats, renew, evaluate another product, or discuss pricing/procurement.",
                "should_create_service_request": "True when support/customer success should follow up. This includes explicit service/support/account/access/billing/training/operational issues AND post-purchase product usage questions from an existing customer such as how to use the purchased product or how the product can help with a workflow.",
                "should_create_product_feedback": "True only when the post describes a defect, incorrect result, missing capability, feature gap, usability limitation, enhancement request, or product-quality issue that product management should review. Do not create product feedback for a normal how-to/product-usage question.",
                "should_create_upsell_crosssell": "True only when an existing customer shows interest in an additional product, module, upgrade, add-on, expansion, or cross-sell/upsell motion.",
            },
            "decision_boundaries": [
                "The primary intent label is not enough. Object creation must be decided from the post's business meaning.",
                "Neutral sentiment and low urgency do not mean no object. A neutral existing customer usage question can still require a support/service request.",
                "A post-purchase usage question is not a lead and not a sales opportunity by itself. Route it to service/support plus knowledge base only.",
                "A prospect asking for a solution to a business problem is a sales opportunity or lead depending on maturity of the ask.",
                "A current customer asking about expansion, another product, add-ons, more seats, renewal, or upgrade may be an upsell/cross-sell and can create sales notification, but it is not a new lead.",
                "A defect/bug/wrong output/feature gap is product feedback and normally also needs a service request for customer follow-up.",
                "When the post asks only for general product information and no customer follow-up object is needed, all should_* booleans can be false.",
                "Return concrete evidence phrases from the post/comment/metadata.",
            ],
            "examples_for_decision_boundary_only": [
                {
                    "scenario": "Prospect asks for a solution to reduce attorney research time.",
                    "policy": "sales notification true; lead may be true if early-stage/unknown; service false; product feedback false.",
                },
                {
                    "scenario": "Existing customer says they bought/licensed the product and asks how it can help create case strategy.",
                    "policy": "service request true for product-usage support; sales false; lead false; product feedback false.",
                },
                {
                    "scenario": "Customer says product returns incorrect results or cannot export citations.",
                    "policy": "product feedback true and service request true; sales false; lead false.",
                },
            ],
        }
        llm_output = self.invoke_llm(
            system_prompt=self.prompt_config.get(
                "business_object_decision_agent",
                "You are a business object routing decision agent.",
            ),
            user_prompt=to_json_text(payload),
            output_schema=BusinessObjectDecisionAgentOutput,
        )
        parsed = BusinessObjectDecisionAgentOutput.model_validate(llm_output)
        parsed = self._apply_object_creation_policy(parsed)
        return self.result(
            output=parsed.model_dump(),
            confidence_score=parsed.confidence_score,
            rationale=parsed.rationale,
            evidence=parsed.evidence,
            llm_used=True,
        )

    @staticmethod
    def _apply_object_creation_policy(parsed: BusinessObjectDecisionAgentOutput) -> BusinessObjectDecisionAgentOutput:
        """Normalize contradictions in the analysis-stage decision.

        This is deliberately policy-based, not query-specific. The LLM determines
        customer_lifecycle and request_type. The application then enforces the
        object-creation contract so the router does not create sales/lead/support
        objects from inconsistent booleans.
        """
        updates: dict = {}
        request_type = parsed.request_type
        lifecycle = parsed.customer_lifecycle

        if request_type == "post_purchase_product_usage_support":
            updates.update(
                {
                    "should_capture_lead": False,
                    "should_create_sales_notification": False,
                    "should_create_service_request": True,
                    "should_create_product_feedback": False,
                    "should_create_upsell_crosssell": False,
                    "opportunity_type": "informational_support",
                    "service_reason": parsed.service_reason
                    or "Existing customer/post-purchase product usage question requires support or customer-success follow-up.",
                }
            )

        elif request_type == "service_issue":
            updates.update(
                {
                    "should_capture_lead": False,
                    "should_create_sales_notification": False,
                    "should_create_service_request": True,
                    "opportunity_type": "service_issue",
                    "service_reason": parsed.service_reason or "The post requires customer support follow-up.",
                }
            )

        elif request_type == "product_issue":
            updates.update(
                {
                    "should_capture_lead": False,
                    "should_create_sales_notification": False,
                    "should_create_service_request": True,
                    "should_create_product_feedback": True,
                    "opportunity_type": "product_issue",
                    "service_reason": parsed.service_reason or "The product issue requires customer-facing follow-up.",
                    "product_feedback_reason": parsed.product_feedback_reason
                    or "The post describes a product defect, limitation, feature gap, or quality issue.",
                }
            )

        elif request_type == "lead_generation":
            updates.update(
                {
                    "should_capture_lead": lifecycle != "existing_customer",
                    "should_create_service_request": False,
                    "should_create_product_feedback": False,
                    "opportunity_type": "lead_generation" if lifecycle != "existing_customer" else "none",
                }
            )

        elif request_type in {"new_sales_opportunity", "sales_enquiry"}:
            updates.update(
                {
                    "should_create_sales_notification": True,
                    "should_create_service_request": False,
                    "should_create_product_feedback": False,
                    "opportunity_type": request_type,
                }
            )
            if lifecycle == "existing_customer":
                updates["should_capture_lead"] = False

        elif request_type == "upsell_crosssell":
            updates.update(
                {
                    "should_capture_lead": False,
                    "should_create_sales_notification": True,
                    "should_create_service_request": False,
                    "should_create_product_feedback": False,
                    "should_create_upsell_crosssell": True,
                    "opportunity_type": "upsell_crosssell",
                }
            )

        elif request_type == "no_action_needed":
            updates.update(
                {
                    "should_capture_lead": False,
                    "should_create_sales_notification": False,
                    "should_create_service_request": False,
                    "should_create_product_feedback": False,
                    "should_create_upsell_crosssell": False,
                    "opportunity_type": "none",
                }
            )

        # Existing customers are not new leads. Sales is allowed for upsell,
        # renewal, expansion, or explicit procurement, but not for generic support.
        if lifecycle == "existing_customer" and request_type not in {
            "upsell_crosssell",
            "new_sales_opportunity",
            "sales_enquiry",
            "mixed",
        }:
            updates["should_capture_lead"] = False
            updates["should_create_sales_notification"] = False

        if not updates:
            return parsed
        return parsed.model_copy(update=updates)
