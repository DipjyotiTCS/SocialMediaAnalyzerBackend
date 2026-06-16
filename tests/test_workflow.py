from app.graph.workflow import SocialMediaAgentWorkflow
from app.schemas.social_post import SocialPostInput


def test_single_sales_enquiry_flow_returns_agent_confidence_and_final_confidence(tmp_path, monkeypatch):
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test.db"))
    post = SocialPostInput(
        post_id="P027",
        platform="X",
        user_type="General Counsel",
        post="Looking for a product demo next week.",
        comment="Need evaluation information.",
        mention="@LexisNexisSales",
        likes=95,
        shares=12,
        hashtags="#LegalOps",
        lead_score=99,
    )
    response = SocialMediaAgentWorkflow().process(post)
    assert response.status == "completed"
    assert response.intent["value"] == "sales_enquiry_about_product"
    assert response.final_confidence.score > 0.80
    assert "knowledge_base_agent" in response.selected_agents
    assert "sales_notification_agent" in response.selected_agents
    assert any(result.agent_name == "knowledge_base_agent" for result in response.agent_results)
    assert any(result.agent_name == "presentation_agent" for result in response.agent_results)
    assert all(result.rationale for result in response.agent_results)
    assert all(0.0 <= result.confidence_score <= 1.0 for result in response.agent_results)
    assert response.final_response["public_response"]


def test_service_issue_flow_creates_service_request(tmp_path, monkeypatch):
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test.db"))
    post = SocialPostInput(
        post_id="P016",
        platform="X",
        user_type="Attorney",
        post="Experiencing slow search response times this morning.",
        comment="Has anyone else noticed this?",
        mention="@LexisNexisSupport",
        likes=39,
        shares=3,
        hashtags="#LegalTechSupport",
        lead_score=45,
    )
    response = SocialMediaAgentWorkflow().process(post)
    assert response.intent["value"] == "service_issue_reporting"
    assert "knowledge_base_agent" in response.selected_agents
    assert "service_request_agent" in response.selected_agents
    assert any(result.agent_name == "knowledge_base_agent" for result in response.agent_results)
    assert "service_request_id" in response.final_response["created_objects"]


def test_knowledge_base_agent_runs_for_every_supported_route(tmp_path, monkeypatch):
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test.db"))
    posts = [
        SocialPostInput(post_id="LEAD", platform="LinkedIn", user_type="Corporate Counsel", post="Looking for legal guidance recommendations.", comment="", mention="@LexisNexis", likes=1, shares=0, hashtags="#LegalTech", lead_score=80, expected_category="Lead Generation"),
        SocialPostInput(post_id="SALES", platform="LinkedIn", user_type="Procurement", post="Interested in pricing and a demo.", comment="Contact us.", mention="@LexisNexisSales", likes=1, shares=0, hashtags="#LegalTech", lead_score=95, expected_category="Sales Enquiry"),
        SocialPostInput(post_id="SERVICE", platform="X", user_type="Attorney", post="Unable to access training materials.", comment="Need support.", mention="@LexisNexisSupport", likes=1, shares=0, hashtags="#Support", lead_score=45, expected_category="Service Issue"),
        SocialPostInput(post_id="PRODUCT", platform="X", user_type="Attorney", post="Search filters need improvement.", comment="Would like better filtering.", mention="@LexisNexis", likes=1, shares=0, hashtags="#ProductFeedback", lead_score=50, expected_category="Product Issue"),
        SocialPostInput(post_id="UPSELL", platform="LinkedIn", user_type="Corporate Counsel", post="Current Practical Guidance user exploring Lex Machina.", comment="Would like integration examples.", mention="@LexisNexis", likes=1, shares=0, hashtags="#CrossSell", lead_score=90, expected_category="Upsell/Cross Sell"),
    ]
    workflow = SocialMediaAgentWorkflow()
    for post in posts:
        response = workflow.process(post)
        assert "knowledge_base_agent" in response.selected_agents
        assert any(result.agent_name == "knowledge_base_agent" for result in response.agent_results)
        assert response.agent_results.index(next(result for result in response.agent_results if result.agent_name == "knowledge_base_agent")) < response.agent_results.index(next(result for result in response.agent_results if result.agent_name == "presentation_agent"))


def test_product_issue_reporting_creates_service_request_ticket(tmp_path, monkeypatch):
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test.db"))
    post = SocialPostInput(
        post_id="P_PRODUCT_TICKET",
        platform="X",
        user_type="Corporate User",
        post="The product is not working after purchase and I need help from support.",
        comment="Please create a ticket and follow up.",
        mention="@LexisNexis",
        likes=10,
        shares=2,
        hashtags="#ProductIssue #Support",
        lead_score=70,
        expected_category="Product Issue",
        expected_sentiment="Negative",
    )
    response = SocialMediaAgentWorkflow().process(post)
    assert response.intent["value"] == "product_issue_reporting"
    assert "knowledge_base_agent" in response.selected_agents
    assert "product_feedback_agent" in response.selected_agents
    assert "service_request_agent" in response.selected_agents
    assert any(result.agent_name == "service_request_agent" for result in response.agent_results)
    service_result = next(result for result in response.agent_results if result.agent_name == "service_request_agent")
    assert service_result.output["service_request"]["service_request_id"].startswith("SR-")
    assert response.final_response["created_objects"]["service_request_id"].startswith("SR-")
