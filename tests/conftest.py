from __future__ import annotations

import json

import pytest

from app.core.config_loader import get_settings
from app.core.llm_factory import LLMFactory
from app.services.knowledge_base_service import KnowledgeBaseService


@pytest.fixture(autouse=True)
def patch_llm_factory_for_tests(monkeypatch, tmp_path):
    """Patch external LLM calls in tests only.

    The application code has no mock-mode branch. This fixture replaces the external
    network call during pytest so tests remain deterministic and free.
    """
    get_settings.cache_clear()
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")

    def fake_invoke_structured(self, *, model_name, system_prompt, user_prompt, output_schema):
        payload = _json_payload(user_prompt)
        schema_name = output_schema.__name__
        text = _combined_text(payload)

        if schema_name == "IntentAgentOutput":
            data = _intent(payload, text)
        elif schema_name == "SentimentAgentOutput":
            data = _sentiment(payload, text)
        elif schema_name == "BusinessObjectDecisionAgentOutput":
            data = _business_object_decision(payload, text)
        elif schema_name == "RoutingAgentOutput":
            routes = payload.get("allowed_routes") or ["knowledge_base_agent", "presentation_agent"]
            if "presentation_agent" not in routes:
                routes.append("presentation_agent")
            data = {
                "selected_agents": routes,
                "confidence_score": 0.95,
                "rationale": "Routes match the configured routing rules and business-object decision.",
                "evidence": [f"intent_key={payload.get('intent_key')}", f"sentiment={payload.get('sentiment')}"]
            }
        elif schema_name == "KnowledgeBaseAgentOutput":
            results = payload.get("kb_results") or []
            titles = [item.get("title", "") for item in results if isinstance(item, dict)]
            data = {
                "answer_summary": "Relevant knowledge base context was identified.",
                "relevant_titles": titles[:3],
                "confidence_score": 0.84,
                "rationale": "The returned KB entries are relevant to the post.",
                "evidence": titles[:3],
            }
        elif schema_name == "ServiceRequestAgentOutput":
            data = {
                "issue_type": "Service/support issue requiring follow-up",
                "priority": "Medium",
                "summary": text[:300],
                "confidence_score": 0.88,
                "rationale": "The routed post contains service/support context.",
                "evidence": ["service route selected"],
            }
        elif schema_name == "SalesNotificationAgentOutput":
            data = {
                "priority": "High",
                "sales_team": "Enterprise Legal Sales",
                "recommended_action": "Contact the user and offer a demo or product discussion.",
                "summary": text[:300],
                "confidence_score": 0.94,
                "rationale": "The routed post contains commercial intent.",
                "evidence": ["sales route selected"],
            }
        elif schema_name == "LeadCaptureAgentOutput":
            data = {
                "lead_stage": "New social lead",
                "recommended_action": "Qualify the lead and route to the appropriate owner.",
                "summary": text[:300],
                "confidence_score": 0.87,
                "rationale": "The routed post contains early-stage interest.",
                "evidence": ["lead route selected"],
            }
        elif schema_name == "UpsellCrosssellAgentOutput":
            data = {
                "recommended_product": "Lex Machina" if "lex machina" in text else "Nexis Dossier",
                "use_case": "Complementary legal workflow expansion",
                "recommended_action": "Offer a targeted follow-up and relevant examples.",
                "confidence_score": 0.90,
                "rationale": "The routed post indicates complementary product interest.",
                "evidence": ["upsell/cross-sell route selected"],
            }
        elif schema_name == "ProductFeedbackAgentOutput":
            data = {
                "feedback_theme": "Product enhancement request",
                "product_team_queue": "Practical Guidance Product Feedback",
                "recommended_action": "Log enhancement feedback and correlate with similar posts.",
                "confidence_score": 0.86,
                "rationale": "The routed post describes a product feature gap or product quality issue.",
                "evidence": ["product feedback route selected"],
            }
        elif schema_name == "PresentationAgentOutput":
            created = payload.get("created_objects") or {}
            data = {
                "public_response": "Thanks for reaching out. We can help route this to the right team and provide relevant product information.",
                "internal_summary": f"Created objects: {created}",
                "recommended_action": "Follow up through the selected business workflow.",
                "confidence_score": 0.91,
                "rationale": "The final response is based on upstream agent outputs and final confidence.",
                "evidence": ["presentation route selected"],
            }
        else:
            raise AssertionError(f"No test fake registered for schema {schema_name}")

        return output_schema.model_validate(data)


    def fake_kb_search(self, query, metadata=None, limit=5):
        return [
            {
                "title": "Test KB Article",
                "content": "Deterministic test knowledge-base context.",
                "score": 0.95,
                "metadata": metadata or {},
            }
        ]

    monkeypatch.setattr(KnowledgeBaseService, "search", fake_kb_search)
    monkeypatch.setattr(LLMFactory, "invoke_structured", fake_invoke_structured)
    yield
    get_settings.cache_clear()


def _json_payload(user_prompt: str) -> dict:
    try:
        parsed = json.loads(user_prompt)
        return parsed if isinstance(parsed, dict) else {"items": parsed}
    except Exception:
        return {"raw_prompt": user_prompt}


def _combined_text(payload: dict) -> str:
    post = payload.get("post") or payload.get("input") or {}
    if isinstance(post, dict):
        return "\n".join(str(post.get(k) or "") for k in ["post", "comment", "mention", "hashtags"]).lower()
    return str(post).lower()


def _intent(payload: dict, text: str) -> dict:
    post = payload.get("post") or {}
    expected = str(post.get("expected_category") or "").strip().lower()
    aliases = {
        "lead generation": ("lead_generation", "Lead Generation"),
        "new opportunity generation": ("new_sales_opportunity", "New Sales Opportunity"),
        "customer query": ("customer_query_about_product", "Customer query about product"),
        "service issue": ("service_issue_reporting", "Service related issue reporting"),
        "product issue": ("product_issue_reporting", "Product related issue reporting"),
        "sales enquiry": ("sales_enquiry_about_product", "Sales enquiry about product"),
        "upsell/cross sell": ("upsell_crosssell_opportunity", "Upsell and crosssell opportunity"),
    }
    if expected in aliases:
        key, label = aliases[expected]
        return {"intent_key": key, "intent_label": label, "confidence_score": 0.98, "rationale": "Expected category maps to canonical intent in test fixture.", "evidence": [expected]}
    if any(w in text for w in ["pricing", "licensing", "demo", "demonstration", "rfp", "contact"]):
        return {"intent_key": "sales_enquiry_about_product", "intent_label": "Sales enquiry about product", "confidence_score": 0.94, "rationale": "Buying signals are present.", "evidence": ["sales signal"]}
    if any(w in text for w in ["unable", "issue", "support", "ticket", "login", "access", "training", "slow"]):
        return {"intent_key": "service_issue_reporting", "intent_label": "Service related issue reporting", "confidence_score": 0.90, "rationale": "Support/service signals are present.", "evidence": ["support signal"]}
    return {"intent_key": "customer_query_about_product", "intent_label": "Customer query about product", "confidence_score": 0.82, "rationale": "Default product query in test fixture.", "evidence": [text[:80]]}



def _business_object_decision(payload: dict, text: str) -> dict:
    intent = (payload.get("intent_result") or {}).get("intent_key") or ""
    sentiment = (payload.get("sentiment_result") or {}).get("sentiment") or "Neutral"

    existing_customer = any(
        phrase in text
        for phrase in [
            "bought a license",
            "bought license",
            "purchased",
            "licensed",
            "current user",
            "current customer",
            "our team uses",
            "for my team",
        ]
    )
    post_purchase_usage = existing_customer and any(
        phrase in text
        for phrase in [
            "how can the product help",
            "how can it help",
            "how do i use",
            "how to use",
            "case strategy",
            "onboarding",
            "training",
            "usage",
        ]
    )
    product_problem = any(
        phrase in text
        for phrase in [
            "wrong result",
            "incorrect result",
            "missing feature",
            "feature gap",
            "does not support",
            "can't export",
            "cannot export",
            "bug",
            "product issue",
            "not working after purchase",
        ]
    ) or intent == "product_issue_reporting"
    service_problem = any(
        phrase in text
        for phrase in [
            "unable",
            "not working",
            "login",
            "access",
            "billing issue",
            "support ticket",
            "system down",
            "training issue",
        ]
    ) or intent in {"service_issue_reporting", "product_issue_reporting"}
    sales_interest = (
        not post_purchase_usage
        and not service_problem
        and not product_problem
        and (
            any(
                phrase in text
                for phrase in [
                    "pricing",
                    "licensing",
                    "demo",
                    "demonstration",
                    "rfp",
                    "contact our team",
                    "need a solution",
                    "looking for a solution",
                    "reduce attorney research time",
                    "reduce research time",
                    "implementation",
                ]
            )
            or intent in {"new_sales_opportunity", "sales_enquiry_about_product"}
        )
    )
    lead_interest = intent == "lead_generation" and not existing_customer
    upsell_interest = existing_customer and any(
        phrase in text
        for phrase in ["add seats", "upgrade", "renewal", "another product", "add-on", "expand", "more users"]
    )

    if product_problem:
        request_type = "product_issue"
        opportunity_type = "product_issue"
    elif service_problem:
        request_type = "service_issue"
        opportunity_type = "service_issue"
    elif post_purchase_usage:
        request_type = "post_purchase_product_usage_support"
        opportunity_type = "informational_support"
    elif upsell_interest:
        request_type = "upsell_crosssell"
        opportunity_type = "upsell_crosssell"
    elif sales_interest:
        request_type = "sales_enquiry"
        opportunity_type = "sales_enquiry"
    elif lead_interest:
        request_type = "lead_generation"
        opportunity_type = "lead_generation"
    else:
        request_type = "general_product_information"
        opportunity_type = "none"

    customer_lifecycle = "existing_customer" if existing_customer else ("prospect" if (sales_interest or lead_interest) else "unknown")
    should_service = bool(service_problem or product_problem or post_purchase_usage)
    should_product_feedback = bool(product_problem)
    should_sales = bool((sales_interest or upsell_interest) and not service_problem and not product_problem and not post_purchase_usage)
    should_lead = bool(lead_interest)

    return {
        "customer_lifecycle": customer_lifecycle,
        "request_type": request_type,
        "should_capture_lead": should_lead,
        "should_create_sales_notification": should_sales,
        "should_create_service_request": should_service,
        "should_create_product_feedback": should_product_feedback,
        "should_create_upsell_crosssell": bool(upsell_interest),
        "opportunity_type": opportunity_type,
        "sales_reason": "The post expresses a business need or buying/evaluation signal." if should_sales else "",
        "service_reason": "The post indicates a customer-facing service/support follow-up is needed." if should_service else "",
        "product_feedback_reason": "The post indicates a product defect, feature gap, or product-quality issue." if should_product_feedback else "",
        "confidence_score": 0.92,
        "rationale": f"Object creation decision evaluated independently from intent={intent} and sentiment={sentiment}.",
        "evidence": [text[:120]],
    }

def _sentiment(payload: dict, text: str) -> dict:
    post = payload.get("post") or {}
    expected = str(post.get("expected_sentiment") or "").strip().title()
    if expected in {"Positive", "Neutral", "Negative"}:
        return {"sentiment": expected, "urgency": "Low", "confidence_score": 0.97, "rationale": "Expected sentiment is used by test fixture.", "evidence": [expected]}
    negative = any(w in text for w in ["unable", "issue", "slow", "waiting", "not working", "delays", "longer"])
    positive = any(w in text for w in ["excellent", "great", "valuable", "helped", "saved", "recommend"])
    if negative:
        return {"sentiment": "Negative", "urgency": "Medium", "confidence_score": 0.87, "rationale": "Negative/friction signals are present.", "evidence": ["negative signal"]}
    if positive:
        return {"sentiment": "Positive", "urgency": "Low", "confidence_score": 0.89, "rationale": "Positive signals are present.", "evidence": ["positive signal"]}
    return {"sentiment": "Neutral", "urgency": "Low", "confidence_score": 0.80, "rationale": "Primarily informational/evaluative tone.", "evidence": [text[:80]]}
