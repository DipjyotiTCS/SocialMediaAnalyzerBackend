from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient

from app.main import app
from app.services.result_store import ResultStore


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["default_models"]["intent"] == "gpt-5.4-nano"


def test_process_single_endpoint():
    response = client.post(
        "/api/social/process",
        json={
            "post_id": "P146",
            "platform": "LinkedIn",
            "user_type": "Procurement Manager",
            "post": "Interested in pricing and implementation services for a 500-user deployment.",
            "comment": "Can someone contact our team?",
            "mention": "@LexisNexisSales",
            "likes": 161,
            "shares": 24,
            "hashtags": "#EnterpriseSoftware #LegalTech",
            "lead_score": 99,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["intent"]["value"] == "sales_enquiry_about_product"
    assert payload["final_confidence"]["score"] > 0.80
    assert "knowledge_base_agent" in payload["selected_agents"]
    assert any(item["agent_name"] == "knowledge_base_agent" for item in payload["agent_results"])
    assert any(item["agent_name"] == "presentation_agent" for item in payload["agent_results"])


def test_batch_endpoint_processes_sample_file():
    sample = Path("tests/data/DataforSocialMediaCustomerFeedbackData2.txt")
    with sample.open("rb") as handle:
        response = client.post(
            "/api/social/process/batch",
            files={"file": (sample.name, handle, "text/csv")},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["total_records"] == 150
    assert payload["successful"] == 150
    assert payload["failed"] == 0



def test_top_social_posts_endpoint():
    response = client.get("/api/social/posts/top15")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["limit"] == 15
    assert "records" in payload
    if payload["records"]:
        first_record = payload["records"][0]
        assert "id" in first_record
        assert "post_id" in first_record
        assert "source_type" in first_record
        assert "created_at" in first_record
        assert "input_json" in first_record


def test_store_social_post_endpoint():
    response = client.post(
        "/api/social/posts",
        json={
            "post_id": "POST-STORE-001",
            "source_type": "api",
            "batch_id": "BATCH-STORE-TEST",
            "platform": "X",
            "user_type": "Customer",
            "post": "Need help with the latest billing issue on my account.",
            "comment": "Please create a support ticket.",
            "mention": "@SupportTeam",
            "likes": 12,
            "shares": 3,
            "hashtags": "#Support #Billing",
            "lead_score": 42,
            "expected_category": "service_issue_reporting",
            "expected_sentiment": "negative",
        },
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["status"] == "completed"
    record = payload["record"]
    assert record["post_id"] == "POST-STORE-001"
    assert record["batch_id"] == "BATCH-STORE-TEST"
    assert record["source_type"] == "api"
    assert record["platform"] == "X"
    assert record["post"] == "Need help with the latest billing issue on my account."
    assert record["mention"] == "@SupportTeam"
    assert record["likes"] == 12
    assert record["shares"] == 3
    assert record["hashtags"] == "#Support #Billing"
    assert record["input_json"]["expected_category"] == "service_issue_reporting"

    top_response = client.get("/api/social/posts?limit=1")
    assert top_response.status_code == 200
    latest_record = top_response.json()["records"][0]
    assert latest_record["post_id"] == "POST-STORE-001"


def test_save_processing_result_does_not_insert_social_post(tmp_path):
    store = ResultStore(db_path=tmp_path / "process_only.db")

    store.save_result(
        {
            "post_id": "PROCESS-NO-STORE-001",
            "batch_id": None,
            "source_type": "api",
            "input": {
                "post_id": "PROCESS-NO-STORE-001",
                "platform": "LinkedIn",
                "post": "Only process this record; do not store it as a raw social post.",
            },
            "intent": {"value": "customer_query_about_product"},
            "sentiment": {"value": "Neutral"},
            "selected_agents": ["knowledge_base_agent", "presentation_agent"],
            "agent_results": [],
            "final_confidence": {"score": 0.91, "rationale": "unit test"},
            "final_response": {"public_response": "Processed."},
        }
    )

    with sqlite3.connect(tmp_path / "process_only.db") as conn:
        social_posts_count = conn.execute(
            "SELECT COUNT(*) FROM social_posts WHERE post_id = ?",
            ("PROCESS-NO-STORE-001",),
        ).fetchone()[0]
        processing_results_count = conn.execute(
            "SELECT COUNT(*) FROM social_processing_results WHERE post_id = ?",
            ("PROCESS-NO-STORE-001",),
        ).fetchone()[0]

    assert social_posts_count == 0
    assert processing_results_count == 1


def test_customer_product_query_with_solution_need_creates_sales_notification():
    response = client.post(
        "/api/social/process",
        json={
            "post_id": "SALES-MISCLASSIFIED-001",
            "platform": "LinkedIn",
            "user_type": "Prospect",
            "post": "Need a solution to reduce attorney research time.",
            "likes": 4,
            "shares": 1,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["intent"]["value"] == "customer_query_about_product"
    assert payload["sentiment"]["value"] == "Neutral"
    assert payload["business_object_decision"]["should_create_sales_notification"] is True
    assert "knowledge_base_agent" in payload["selected_agents"]
    assert "sales_notification_agent" in payload["selected_agents"]
    assert any(item["agent_name"] == "business_object_decision_agent" for item in payload["agent_results"])
    assert any(item["agent_name"] == "sales_notification_agent" for item in payload["agent_results"])
    assert payload["final_response"]["created_objects"].get("sales_notification_id", "").startswith("SALES-")


def test_product_issue_creates_product_feedback_and_service_request():
    response = client.post(
        "/api/social/process",
        json={
            "post_id": "PRODUCT-ISSUE-001",
            "platform": "X",
            "user_type": "Customer",
            "post": "The product returns incorrect result in attorney research and cannot export citations.",
            "likes": 2,
            "shares": 0,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["business_object_decision"]["should_create_product_feedback"] is True
    assert payload["business_object_decision"]["should_create_service_request"] is True
    assert "product_feedback_agent" in payload["selected_agents"]
    assert "service_request_agent" in payload["selected_agents"]
    assert any(item["agent_name"] == "product_feedback_agent" for item in payload["agent_results"])
    assert any(item["agent_name"] == "service_request_agent" for item in payload["agent_results"])
    created = payload["final_response"]["created_objects"]
    assert created.get("service_request_id", "").startswith("SR-")
    assert created.get("product_feedback_theme")


def test_existing_customer_product_usage_query_creates_only_service_request():
    response = client.post(
        "/api/social/process",
        json={
            "post_id": "POST-PURCHASE-USAGE-001",
            "platform": "LinkedIn",
            "user_type": "Customer",
            "post": "Bought a license for Lex Machina for my team. How can the product help us create case strategy?",
            "likes": 5,
            "shares": 1,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    decision = payload["business_object_decision"]
    assert payload["intent"]["value"] == "customer_query_about_product"
    assert payload["sentiment"]["value"] == "Neutral"
    assert decision["customer_lifecycle"] == "existing_customer"
    assert decision["request_type"] == "post_purchase_product_usage_support"
    assert decision["should_create_service_request"] is True
    assert decision["should_create_sales_notification"] is False
    assert decision["should_capture_lead"] is False
    assert decision["should_create_product_feedback"] is False
    assert "knowledge_base_agent" in payload["selected_agents"]
    assert "service_request_agent" in payload["selected_agents"]
    assert "sales_notification_agent" not in payload["selected_agents"]
    assert "lead_capture_agent" not in payload["selected_agents"]
    assert "product_feedback_agent" not in payload["selected_agents"]
    created = payload["final_response"]["created_objects"]
    assert created.get("service_request_id", "").startswith("SR-")
    assert "sales_notification_id" not in created
    assert "lead_id" not in created
    assert "product_feedback_theme" not in created
