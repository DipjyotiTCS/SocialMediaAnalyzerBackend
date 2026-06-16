# Verification Notes

## Changes made

- Removed the hardcoded in-memory knowledge-base records from `app/services/knowledge_base_service.py`.
- Added a FAISS-backed knowledge-base service.
- Added PDF ingestion endpoint: `POST /api/knowledge-base/ingest/pdf`.
- Added FAISS status endpoint: `GET /api/knowledge-base/status`.
- Added direct FAISS search endpoint: `POST /api/knowledge-base/search`.
- Added clear endpoint: `DELETE /api/knowledge-base/clear`.
- Updated `KnowledgeBaseAgent` to call FAISS retrieval before its LLM call.
- Updated workflow so the Knowledge Base Agent receives identified metadata from the intent and sentiment agents.
- Added OpenAI embedding settings.
- Added `pypdf`, `faiss-cpu`, and `numpy` to requirements.
- Added global open CORS for all APIs.
- Removed `.env` from the packaged zip and added a sanitized `.env.example`.

## Expected FAISS flow

```text
Uploaded PDF
  -> pypdf text extraction
  -> chunking
  -> OpenAI embeddings
  -> FAISS IndexFlatIP with normalized vectors
  -> docstore.json metadata
  -> KnowledgeBaseAgent searches FAISS using post text + metadata
  -> retrieved chunks are sent to LLM for response/rationale
```

## Key APIs

```text
POST   /api/knowledge-base/ingest/pdf
GET    /api/knowledge-base/status
POST   /api/knowledge-base/search
DELETE /api/knowledge-base/clear
POST   /api/social/process
POST   /api/social/process/batch
```

## Local verification performed

```bash
python -m compileall app tests
pytest -q
python -c "from app.main import app; print(app.title)"
```

The pytest suite patches external LLM calls only in tests. Real PDF ingestion and real FAISS search require valid `OPENAI_API_KEY` because OpenAI embeddings are used.

## Manual CORS preflight check

```bash
curl -i -X OPTIONS "http://127.0.0.1:8000/api/knowledge-base/ingest/pdf" \
  -H "Origin: https://any-client.example.com" \
  -H "Access-Control-Request-Method: POST" \
  -H "Access-Control-Request-Headers: content-type"
```

Expected header:

```text
access-control-allow-origin: *
```


## KB Agent Always-On Routing Check

Verified that the knowledge base agent is present in every route and is executed before the presentation agent.

Commands run from a clean project copy:

```bash
pytest -q
python -c "from app.main import app; print(app.title)"
```

Result:

```text
8 passed
Social Media Agentic Feedback Solution
```

Additional checks:

- `app/config/routing_rules.yaml` includes `knowledge_base_agent` for all intent/sentiment route combinations.
- `RoutingAgent._ensure_mandatory_routes(...)` guarantees `knowledge_base_agent` and `presentation_agent` remain selected even if the LLM omits them.
- `SocialMediaAgentWorkflow._ensure_mandatory_agents(...)` is a final safety guard before downstream execution.
- Workflow tests confirm `knowledge_base_agent` runs for lead, sales, service, product issue, and upsell/cross-sell routes.

## Product issue service-ticket routing update

Updated routing so `product_issue_reporting` always includes `service_request_agent` for Positive, Neutral, and Negative sentiment flows.

Additional safeguards added:

- `RoutingAgent` enforces `service_request_agent` for `service_issue_reporting` and `product_issue_reporting`.
- `SocialMediaAgentWorkflow` applies the same safety guard before downstream agents execute.
- Product issue flows now create a dummy service ticket and expose its `service_request_id` in `final_response.created_objects`.

Validation:

```text
9 passed
```

## Additional post storage API check

Added and validated:

```text
POST /api/social/posts
```

This endpoint stores a social post directly into the `social_posts` table without running the analysis workflow. It accepts the full social post request payload, including `platform`, `post`, `comment`, `mention`, `likes`, `shares`, `hashtags`, `lead_score`, `expected_category`, `expected_sentiment`, plus storage metadata `source_type` and `batch_id`.

Validation command:

```bash
pytest -q tests/test_api.py::test_store_social_post_endpoint
```

Focused validation result in this packaging environment:

```bash
SQLITE_DB_PATH=/tmp/sm_post_api_test.db pytest -q tests/test_api.py::test_store_social_post_endpoint tests/test_api.py::test_top_social_posts_endpoint
```

```text
2 passed
```

Note: a full `pytest -q` run in this packaging environment is blocked by missing FAISS runtime dependency (`faiss` / `faiss-cpu`). The new post-store endpoint itself does not depend on FAISS.


## Business-object creation routing precision

Added a dedicated `BusinessObjectDecisionAgent` between intent/sentiment analysis and routing.

Purpose:

```text
Classify the post once, then independently decide which business objects should be created.
```

This avoids missed tickets when the primary intent is close but not specific enough, for example:

```text
Need a solution to reduce attorney research time.
```

That post may still be classified as `customer_query_about_product`, but the new object decision sets:

```text
should_create_sales_notification = true
```

and the router then includes:

```text
sales_notification_agent
```

Also added product-issue precision: product defects, feature gaps, incorrect results, missing capabilities, or usability limitations can trigger both:

```text
product_feedback_agent
service_request_agent
```

Focused validation command:

```bash
pytest -q tests/test_api.py::test_save_processing_result_does_not_insert_social_post tests/test_api.py::test_store_social_post_endpoint tests/test_api.py::test_top_social_posts_endpoint tests/test_api.py::test_customer_product_query_with_solution_need_creates_sales_notification tests/test_api.py::test_product_issue_creates_product_feedback_and_service_request
```

Result:

```text
5 passed
```

Full validation command:

```bash
pytest -q
```

Result:

```text
14 passed
```

## Analysis-stage object creation precision update

Updated object creation so the analysis stage, not broad intent/sentiment routing, controls ticket/notification creation.

Key behavior:

```text
Intent Agent + Sentiment Agent
        ↓
BusinessObjectDecisionAgent identifies customer_lifecycle + request_type + should_* object booleans
        ↓
RoutingAgent creates only the object-agent routes requested by BusinessObjectDecisionAgent
```

Important fixes:

- Existing-customer post-purchase product usage questions now create a service/support request only.
- Existing-customer usage questions do not create a lead, sales notification, or product feedback unless the analysis stage identifies expansion/sales/product-defect signals.
- Sales/lead creation is reserved for prospect/unknown buying, evaluation, solution-seeking, procurement, demo, pricing, or implementation signals.
- Product feedback is reserved for defects, incorrect results, missing capability, feature gaps, enhancement requests, or usability/product-quality issues.
- The router no longer creates business-object agents directly from the broad YAML intent route when the `BusinessObjectDecisionAgent` says the object should not exist.

Regression example added:

```text
Bought a license for Lex Machina for my team. How can the product help us create case strategy?
```

Expected object decision:

```text
customer_lifecycle = existing_customer
request_type = post_purchase_product_usage_support
should_create_service_request = true
should_create_sales_notification = false
should_capture_lead = false
should_create_product_feedback = false
```

Validation command:

```bash
pytest -q
```

Result:

```text
15 passed
```
