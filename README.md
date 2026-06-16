# Social Media Agentic Feedback Solution

FastAPI + LangGraph-style agentic backend for processing social media posts/comments tagged for an organization.

It supports:

- Single-request API processing
- CSV batch upload processing
- Intent analysis agent
- Sentiment analysis agent
- LLM-assisted routing based on intent + sentiment
- Downstream business agents
- FAISS-backed PDF knowledge base
- Knowledge Base Agent retrieval from FAISS instead of hardcoded records
- Presentation/final response generation
- Agent-level confidence, rationale, evidence, model name, and LLM usage flag
- Final confidence aggregation in the presentation layer
- SQLite persistence
- Global open CORS for all APIs

## Important: no mock mode in application code

This version has no application mock-mode fallback. Every active agent calls the configured LLM through the common LLM factory:

```text
BaseAgent.invoke_llm(...) -> LLMFactory.invoke_structured(...) -> ChatOpenAI(...).with_structured_output(...)
```

If `OPENAI_API_KEY` is missing, invalid, or the model call fails, the API call fails loudly. The tests patch the LLM factory only inside pytest so local validation does not make external calls.

## Knowledge base architecture

The previous in-memory hardcoded knowledge-base records have been removed.

The Knowledge Base Agent now uses this flow:

```text
PDF upload
  -> extract text with pypdf
  -> split into chunks
  -> generate OpenAI embeddings
  -> store vectors in local FAISS index
  -> store chunk metadata in local JSON docstore
  -> Knowledge Base Agent searches FAISS using post text + identified metadata
  -> retrieved chunks are sent to gpt-5.4-mini for answer/rationale generation
```

Default FAISS files are stored under:

```text
data/knowledge_base/faiss_index/
├── index.faiss
├── docstore.json
└── manifest.json
```

## Setup

```bash
cd Social_media_post_analyzer
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configure environment

Copy the example file:

```bash
cp .env.example .env
```

Set your key in `.env`:

```env
OPENAI_API_KEY=your_api_key_here
LLM_LOG_REQUEST_RESPONSE=true
LLM_LOG_MAX_CHARS=12000

OPENAI_EMBEDDING_MODEL=text-embedding-3-small
KB_FAISS_INDEX_DIR=data/knowledge_base/faiss_index
KB_CHUNK_SIZE=900
KB_CHUNK_OVERLAP=150
KB_SEARCH_TOP_K=5
```

## Run

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

## Knowledge-base APIs

### 1. Ingest a PDF into FAISS

```bash
curl -X POST "http://127.0.0.1:8000/api/knowledge-base/ingest/pdf?replace_existing=true" \
  -F "file=@lexisnexis_product_profiles.pdf"
```

Use `replace_existing=true` to rebuild the FAISS index using only the uploaded PDF.
Use `replace_existing=false` to append the PDF to the current index; the service rebuilds the local FAISS index with the old and new chunks.

### 2. Check FAISS knowledge-base status

```bash
curl http://127.0.0.1:8000/api/knowledge-base/status
```

Expected after successful ingestion:

```json
{
  "status": "ready",
  "index_exists": true,
  "docstore_exists": true,
  "total_chunks": 12,
  "embedding_model": "text-embedding-3-small"
}
```

### 3. Test direct FAISS search

```bash
curl -X POST "http://127.0.0.1:8000/api/knowledge-base/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Does Practical Guidance include contract templates and checklists?",
    "limit": 3,
    "metadata": {
      "intent_key": "customer_query_about_product",
      "sentiment": "Neutral",
      "platform": "LinkedIn"
    }
  }'
```

### 4. Clear the local FAISS knowledge base

```bash
curl -X DELETE "http://127.0.0.1:8000/api/knowledge-base/clear"
```

## Social processing APIs

```text
GET  /health
GET  /api/config/intents
GET  /api/config/sentiments
GET  /api/config/routing-rules
GET  /api/config/models
POST /api/social/process
POST /api/social/process/batch
GET  /api/social/results/{batch_id}
GET  /api/social/results/post/{post_id}
GET  /api/social/posts/top15
GET  /api/social/posts?limit=15
POST /api/social/posts
```


## More precise ticket / notification creation

`/api/social/process` now separates the primary classification from the object-creation decision.

The flow is now:

```text
Intent Agent + Sentiment Agent
        ↓
BusinessObjectDecisionAgent
        ↓
RoutingAgent
        ↓
Downstream object agents
```

This means a post can still be classified as `customer_query_about_product`, but the workflow now uses a separate analysis-stage object decision to determine the correct object, if any. The router no longer creates business objects merely because the primary intent label is close.

Examples:

```text
Need a solution to reduce attorney research time.
```

Expected behavior for a prospect/unknown user:

```text
intent = customer_query_about_product
sentiment = Neutral
business_object_decision.customer_lifecycle = prospect|unknown
business_object_decision.request_type = sales_enquiry
business_object_decision.should_create_sales_notification = true
selected_agents includes sales_notification_agent
final_response.created_objects.sales_notification_id = SALES-...
```

```text
Bought a license for Lex Machina for my team. How can the product help us create case strategy?
```

Expected behavior for an existing customer asking for product usage guidance:

```text
intent = customer_query_about_product
sentiment = Neutral
business_object_decision.customer_lifecycle = existing_customer
business_object_decision.request_type = post_purchase_product_usage_support
business_object_decision.should_create_service_request = true
business_object_decision.should_create_sales_notification = false
business_object_decision.should_capture_lead = false
business_object_decision.should_create_product_feedback = false
selected_agents includes service_request_agent
selected_agents does not include sales_notification_agent or lead_capture_agent
final_response.created_objects.service_request_id = SR-...
```

Product issues are also evaluated independently from the primary intent. If the post indicates a product defect, feature gap, incorrect result, missing capability, or usability limitation, the object decision selects `product_feedback_agent` and `service_request_agent`, so both product triage and customer follow-up are triggered.

The process response now includes a top-level `business_object_decision` block for easier debugging. The detailed decision is also present in `agent_results` under `business_object_decision_agent`.

## Single request example

Ingest a PDF first if you expect the Knowledge Base Agent to return product context.

```bash
curl -X POST "http://127.0.0.1:8000/api/social/process" \
  -H "Content-Type: application/json" \
  -d '{
    "post_id":"P027",
    "platform":"X",
    "user_type":"General Counsel",
    "post":"Does Practical Guidance include contract templates and legal checklists?",
    "comment":"Need evaluation information.",
    "mention":"@LexisNexisSales",
    "likes":95,
    "shares":12,
    "hashtags":"#LegalOps",
    "lead_score":99
  }'
```

The `knowledge_base_agent` output now includes:

```json
{
  "retrieval_source": "local_faiss_vector_database",
  "identified_metadata": { ... },
  "kb_results": [ ... retrieved FAISS chunks ... ],
  "answer_summary": "...",
  "relevant_titles": [ ... ]
}
```

## Batch upload example

```bash

Fetch latest stored social posts from `social_posts` table:

```bash
curl "http://127.0.0.1:8000/api/social/posts/top15"

# Optional configurable limit, capped at 100
curl "http://127.0.0.1:8000/api/social/posts?limit=15"
```

Each record includes the table fields (`id`, `post_id`, `batch_id`, `source_type`, `created_at`, `input_json`) and the parsed post fields (`platform`, `post`, `comment`, `mention`, `likes`, `shares`, `hashtags`, etc.) at the top level.

curl -X POST "http://127.0.0.1:8000/api/social/process/batch" \
  -F "file=@tests/data/DataforSocialMediaCustomerFeedbackData2.txt"
```

A full batch can make many real LLM calls. Start with single-record testing before running a 150-row file.

## LLM request/response console logs

The application logs every structured LLM call from the common LLM factory. This includes call id, model name, output schema, system prompt, user prompt, and structured response.

```env
LLM_LOG_REQUEST_RESPONSE=true
LLM_LOG_MAX_CHARS=12000
```

Use this for full logs:

```env
LLM_LOG_MAX_CHARS=0
```

Disable prompt/response logging:

```env
LLM_LOG_REQUEST_RESPONSE=false
```

## CORS

CORS is enabled globally for all APIs and all browser origins:

```text
allow_origins=["*"]
allow_methods=["*"]
allow_headers=["*"]
allow_credentials=false
```

## Tests

```bash
pytest -q
```

The test suite patches external LLM calls only during pytest. It does not patch or enable mock mode in the application itself.


## Knowledge Base Agent in Every Flow

The routed workflow now guarantees that `knowledge_base_agent` runs for every social post analysis, regardless of the detected intent or sentiment. This is enforced in three places:

1. `app/config/routing_rules.yaml` includes `knowledge_base_agent` in every configured route.
2. `app/agents/routing_agent.py` always adds `knowledge_base_agent` and `presentation_agent` to the selected route list.
3. `app/graph/workflow.py` applies a final safety guard before downstream execution and runs `knowledge_base_agent` before the final presentation step.

The knowledge base agent retrieves context from the local FAISS vector database. It no longer depends on hardcoded in-memory product documents. Upload a PDF through `POST /api/knowledge-base/ingest/pdf` before running production analyses if you want populated `kb_results`. If no FAISS index exists yet, the knowledge base agent still runs and reports that no relevant KB context was available.

### Product issue service tickets

For issue-reporting intents, the workflow always creates a service ticket through `service_request_agent`.
This applies to both:

- `service_issue_reporting`
- `product_issue_reporting`

The created ticket number is returned in the service agent output and in the final response under:

```json
final_response.created_objects.service_request_id
```

### Store a social post without running analysis

Use this endpoint when you only want to add a post record to the `social_posts` table. It stores the post payload in `input_json` and also populates the table-level `post_id`, `batch_id`, `source_type`, and `created_at` values.

```bash
curl -X POST http://127.0.0.1:8000/api/social/posts \
  -H "Content-Type: application/json" \
  -d '{
    "post_id": "P001",
    "source_type": "api",
    "batch_id": "BATCH-DEMO-001",
    "platform": "X",
    "user_type": "Customer",
    "post": "Need help with a billing issue.",
    "comment": "Please create a support ticket.",
    "mention": "@SupportTeam",
    "likes": 12,
    "shares": 3,
    "hashtags": "#Support #Billing",
    "lead_score": 42,
    "expected_category": "service_issue_reporting",
    "expected_sentiment": "negative"
  }'
```

Required request fields: `platform`, `post`. Optional request fields: `post_id`, `source_type`, `batch_id`, `user_type`, `comment`, `mention`, `likes`, `shares`, `hashtags`, `lead_score`, `expected_category`, `expected_sentiment`.

Response:

```json
{
  "status": "completed",
  "message": "Social post stored successfully.",
  "record": {
    "id": 1,
    "post_id": "P001",
    "batch_id": "BATCH-DEMO-001",
    "source_type": "api",
    "created_at": "2026-06-15T00:00:00+00:00",
    "platform": "X",
    "post": "Need help with a billing issue.",
    "input_json": {
      "platform": "X",
      "post": "Need help with a billing issue."
    }
  }
}
```
