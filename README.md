# September AI - Inference System

**Embedding-Based Model Selection with Decision Agent Architecture**

---

## 🏗️ Architecture Overview

This system uses a **stateless Decision Agent** with **embedding-based candidate selection** to intelligently route requests to the most suitable LLM model from Groq's API.

### Complete Flow

```
User Request
   ↓
Session & Model Object Creation (PostgreSQL)
   ↓
Prompt Embedding Generation
   ↓
Local Embedding Store
(Similarity Search → Top-K Candidate Models)
   ↓
DECISION AGENT
   ├─ Category-Based Elimination (hard filters)
   │   - Task suitability elimination
   │   - Prompt size / context window check
   │   - Availability & health check
   │   - Rate-limit elimination
   │   - Latency constraint elimination
   │   - Cost category elimination
   ├─ Predictive Performance Scoring
   ├─ Threshold & Cascade Filtering
   └─ Ranked Model List
   ↓
Fallback Execution Trajectory
   ↓
Response Formatting
   ↓
Final Response to User
```

### Key Features

✅ **No LLM for Routing**: Decision Agent uses deterministic logic (NO LLM calls)  
✅ **Embedding-Based Selection**: Similarity search finds best candidates  
✅ **Elimination Filters**: Hard constraints remove unsuitable models  
✅ **Performance Scoring**: Predictive scoring ranks remaining models  
✅ **Fallback System**: Sequential execution with full trajectory tracking  
✅ **PostgreSQL Tracking**: Complete audit trail of decisions and attempts  
✅ **Stateless Agent**: Pure function, no side effects  

---

## � Quick Start

### Prerequisites

- Python 3.8+
- PostgreSQL 12+
- Groq API Key ([Get it here](https://console.groq.com/keys))

### Installation

1. **Clone the repository:**
```bash
git clone <your-repo-url>
cd September-AI-Project-2
```

2. **Create virtual environment:**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Setup environment variables:**
   - Copy `.env.example` to `.env`
   - Update the following values:
```bash
# Required
GROQ_API_KEY=your_actual_groq_api_key

# PostgreSQL (update if needed)
POSTGRES_USER=your_username
POSTGRES_PASSWORD=your_password
POSTGRES_DB=your_database_name
POSTGRES_HOST=127.0.0.1
POSTGRES_PORT=5432
```

5. **Setup data files:**
```bash
# Copy template files
copy model_limit\usage_data.json.example model_limit\usage_data.json
copy model_limit\performance_data.json.example model_limit\performance_data.json
copy static\User_Login\users.json.example static\User_Login\users.json
```

6. **Initialize the database:**
```bash
python model_registration/init_model_db.py
python model_object_creation/init_db.py
```

7. **Start the server:**
```bash
python main.py
```

8. **Access the application:**
   - API: http://localhost:8000
   - Docs: http://localhost:8000/docs
   - UI: http://localhost:8000/static/index.html

---

## �📊 Decision Agent

The **Decision Agent** is a stateless module that applies elimination logic and scoring to select the best model. It does NOT call any LLM and does NOT execute models.

### Elimination Filters

The Decision Agent applies these hard filters in sequence:

1. **Task Suitability**: Models with similarity score < threshold are eliminated
2. **Context Window**: Models with insufficient context window for prompt length
3. **Availability**: Unhealthy or unavailable models (health check)
4. **Rate Limit**: Models that have exceeded daily quota
5. **Latency Constraint** (optional): Models too slow for requirements
6. **Cost Category** (optional): Models exceeding cost budget

### Performance Scoring

Remaining models are scored using these factors:

- **Task Alignment** (40%): Embedding similarity score
- **Reliability** (25%): Historical success rate
- **Quality** (20%): Output quality rating (1-5)
- **Speed** (10%): Response time category
- **Cost Efficiency** (5%): Resource efficiency rating

**Formula**:
```
Score = (task_alignment × 0.40) + (reliability × 0.25) + 
        (quality × 0.20) + (speed × 0.10) + (cost_efficiency × 0.05)
```

### Cascade Filtering

Optionally reduces the ranked list to only high-performing models:
- Keep models with score ≥ 0.8, OR
- Keep models within 0.15 of the top score

---

## 🔍 Embedding System

### Model Embeddings

Each model has a 16-dimensional capability vector encoding:

```python
[coding, reasoning, math, chat, creative, multilingual, speed, quality,
 context_size, reliability, cost_efficiency, general_purpose,
 technical_writing, summarization, qa, instruction_following]
```

Example for `llama-3.3-70b-versatile`:
```
coding: 0.95, reasoning: 0.95, math: 0.90, chat: 0.85, ...
```

### Similarity Search

1. **Prompt Embedding**: Keywords in user prompt are mapped to the 16 dimensions
2. **Cosine Similarity**: Calculated between prompt and each model embedding
3. **Top-K Selection**: Top 5 models with highest similarity are returned

**Example**:
```
Prompt: "Write a Python function for merge sort"
Keywords detected: "write", "python", "function"
→ High scores on: coding (0.8), technical_writing (0.6), instruction_following (0.7)
→ Top candidate: llama-3.3-70b-versatile (similarity: 0.87)
```

---

## 🔄 Fallback System

Once the Decision Agent produces a ranked list, the **Fallback Handler** executes models sequentially:

```
Ranked List: [Model A (0.85), Model B (0.72), Model C (0.68)]
   ↓
Try Model A → Check rate limit → Execute
   ↓ (if fails)
Try Model B → Check rate limit → Execute
   ↓ (if fails)
Try Model C → Check rate limit → Execute
   ↓
Success → Return response + trajectory
All Failed → Return error + all attempts
```

### Fallback Cases

| Failure | Action |
|---------|--------|
| Rate limit exceeded | Skip to next model |
| API error (400/500) | Try next model |
| Timeout | Try next model |
| All models failed | Return detailed error |

---

## 🗄️ PostgreSQL Tracking

### Model Object Schema

```sql
CREATE TABLE model_objects (
    id VARCHAR(20) PRIMARY KEY,
    session_id UUID NOT NULL,
    user_input TEXT NOT NULL,
    
    -- Embedding & Decision Agent Tracking
    candidate_models JSONB,        -- Initial candidates from similarity search
    eliminated_models JSONB,       -- Models eliminated with reasons
    ranked_models_list JSONB,      -- Final ranked list from Decision Agent
    decision_weights JSONB,        -- Scoring weights used
    
    -- Fallback Execution Tracking
    models_attempted JSONB,        -- Sequential execution attempts
    selected_model VARCHAR(255),   -- Model that succeeded
    failure_reasons JSONB,         -- Why each model failed
    
    -- Status & Metrics
    status VARCHAR(20),            -- CREATED, RUNNING, TERMINATED, FAILED
    latency FLOAT,
    rate_limit_hit BOOLEAN,
    fallback_used BOOLEAN,
    
    created_at TIMESTAMP,
    terminated_at TIMESTAMP
);
```

### Example Data

**candidate_models**:
```json
[
  {"model_id": "llama-3.3-70b-versatile", "similarity_score": 0.87},
  {"model_id": "llama-3.1-70b-versatile", "similarity_score": 0.82},
  {"model_id": "mixtral-8x7b-32768", "similarity_score": 0.76}
]
```

**eliminated_models**:
```json
[
  {
    "model_id": "llama-3.1-8b-instant",
    "reason": "Task suitability too low (similarity: 0.28 < 0.30)"
  },
  {
    "model_id": "gemma2-9b-it",
    "reason": "Rate limit exceeded (100/100 requests used)"
  }
]
```

**ranked_models_list**:
```json
[
  {"model_id": "llama-3.3-70b-versatile", "performance_score": 0.85},
  {"model_id": "mixtral-8x7b-32768", "performance_score": 0.72}
]
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Create `.env` file:
```env
# Required: Groq API Key
GROQ_API_KEY=your_groq_key_here

# Optional: PostgreSQL
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=inference_db
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_password
```

### 3. Run Database Migration (Optional)

```bash
python model_object_creation/init_db.py
python model_object_creation/add_embedding_columns.py
```

### 4. Start Server

```bash
python -m uvicorn main:app --reload --port 8000
```

### 5. Test the API

```bash
curl -X POST http://localhost:8000/infer \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a Python function to calculate fibonacci numbers",
    "user_id": "demo_user"
  }'
```

---

## 📡 API Reference

### POST /infer

Main inference endpoint using Decision Agent architecture.

**Request**:
```json
{
  "prompt": "Your question or task here",
  "user_id": "unique_user_id",
  "session_id": "optional-uuid"  // Optional
}
```

**Response (Success)**:
```json
{
  "success": true,
  "selected_model": "llama-3.3-70b-versatile",
  "model_display_name": "Llama 3.3 70B",
  "response": "def fibonacci(n):\n    ...",
  "usage": {
    "prompt_tokens": 25,
    "completion_tokens": 45,
    "total_tokens": 70
  },
  "session_id": "abc-123-def",
  "latency": 2.34,
  "fallback_used": false,
  "trajectory": {
    "candidates": 5,
    "eliminated": 2,
    "ranked": 3,
    "attempted": 1,
    "filter_stats": {
      "task_suitability": {"passed": 3, "eliminated": 2},
      "context_window": {"passed": 3, "eliminated": 0},
      "rate_limit": {"passed": 3, "eliminated": 0}
    }
  }
}
```

**Response (Failure)**:
```json
{
  "success": false,
  "error": "All models failed to generate response",
  "failure_type": "all_models_exhausted",
  "session_id": "abc-123-def",
  "trajectory": {
    "candidates": 5,
    "eliminated": 2,
    "ranked": 3,
    "attempted": 3,
    "filter_stats": {...}
  },
  "attempted_models": [
    {"model": "llama-3.3-70b", "status": "rate_limited"},
    {"model": "mixtral-8x7b", "status": "api_error"},
    {"model": "gemma2-9b", "status": "timeout"}
  ]
}
```

---

## 📁 Project Structure

```
September-AI-Project-2/
├── main.py                          # FastAPI application
├── requirements.txt                 # Python dependencies
├── .env                             # Environment variables
├── api/
│   ├── __init__.py
│   └── routes.py                    # API endpoints
├── embeddings/                      # 🆕 Embedding System
│   ├── __init__.py
│   ├── model_embeddings.py         # Local embedding store
│   └── similarity_search.py        # Top-K candidate selection
├── decision_agent/                  # 🆕 Decision Agent
│   ├── __init__.py
│   ├── agent.py                    # Main Decision Agent
│   ├── elimination.py              # Category-based filters
│   └── scoring.py                  # Performance scoring
├── fallback/
│   ├── __init__.py
│   └── fallback_handler.py         # Sequential execution
├── core/
│   ├── clients/
│   │   └── groq_client.py          # Groq API client
│   ├── tracking/
│   │   └── usage_tracker.py        # Rate limit tracking
│   └── utils/
│       └── logger.py               # Logging utilities
├── services/
│   ├── __init__.py
│   ├── inference_service.py        # Main orchestration
│   └── response_formatter.py       # Response formatting
├── models/
│   ├── __init__.py
│   └── schemas.py                  # Pydantic models
├── model_object_creation/
│   ├── database.py                 # PostgreSQL connection
│   ├── models.py                   # SQLAlchemy ORM models
│   ├── model_object_service.py     # CRUD operations
│   ├── routes.py                   # Model object API
│   ├── init_db.py                  # Database initialization
│   └── add_embedding_columns.py    # Migration script
└── static/
    └── index.html                  # Web UI
```

---

## 🔧 Configuration & Tuning

### Adjust Similarity Search

```python
# In inference_service.py
candidates = self.similarity_search.find_top_k_candidates(
    prompt=prompt,
    k=5,              # Change number of candidates
    min_similarity=0.0  # Set minimum similarity threshold
)
```

### Adjust Elimination Filters

```python
# In inference_service.py
decision_result = self.decision_agent.decide(
    candidates=candidates,
    prompt_length=prompt_length,
    constraints={
        "min_capability_threshold": 0.3,  # Task suitability cutoff
        "max_latency_ms": 1500,          # Speed requirement
        "max_cost_category": 4,          # Cost limit (1-5 scale)
    }
)
```

### Adjust Performance Scoring Weights

```python
# In decision_agent/scoring.py
scoring_weights = {
    "weight_task_alignment": 0.40,   # Adjust based on priorities
    "weight_reliability": 0.25,
    "weight_quality": 0.20,
    "weight_speed": 0.10,
    "weight_cost": 0.05
}
```

### Enable Cascade Filtering

```python
decision_result = self.decision_agent.decide(
    candidates=candidates,
    prompt_length=prompt_length,
    constraints={
        "cascade_filter": True,             # Enable cascade filtering
        "cascade_top_score_threshold": 0.8,  # Absolute score cutoff
        "cascade_score_gap_threshold": 0.15  # Gap from top model
    }
)
```

---

## 🧪 Testing

### Run Database Migration

```bash
python model_object_creation/add_embedding_columns.py
```

Expected output:
```
Decision Agent Migration Script
==================================================
Connected to PostgreSQL database
Database: inference_db
Host: localhost

Adding candidate_models column...
✓ candidate_models column added
Adding eliminated_models column...
✓ eliminated_models column added

Migration completed successfully!
```

### Test Embedding System

```python
from embeddings import get_similarity_search

search = get_similarity_search()

# Test similarity search
candidates = search.find_top_k_candidates(
    prompt="Write a Python sorting algorithm",
    k=3
)

for i, candidate in enumerate(candidates, 1):
    print(f"{i}. {candidate['model_id']} (similarity: {candidate['similarity_score']:.3f})")
```

### Test Decision Agent

```python
from decision_agent import get_decision_agent

agent = get_decision_agent()

# Mock candidates from similarity search
candidates = [
    {"model_id": "llama-3.3-70b-versatile", "similarity_score": 0.87},
    {"model_id": "mixtral-8x7b-32768", "similarity_score": 0.76}
]

result = agent.decide(
    candidates=candidates,
    prompt_length=150
)

print(f"Ranked: {len(result['ranked_models'])}")
print(f"Eliminated: {len(result['eliminated_models'])}")
```

### Test Full Inference Pipeline

```bash
curl -X POST http://localhost:8000/infer \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain quantum computing in simple terms",
    "user_id": "test_user"
  }' | jq .
```

Check response includes:
- ✓ `trajectory.candidates`: Number of initial candidates
- ✓ `trajectory.eliminated`: Number of filtered models
- ✓ `trajectory.ranked`: Number of ranked models
- ✓ `trajectory.filter_stats`: Breakdown by filter type

---

## 📈 Monitoring & Analytics

### Query Decision Trajectories

```sql
-- View recent decisions
SELECT 
    id,
    jsonb_array_length(candidate_models) as candidates,
    jsonb_array_length(eliminated_models) as eliminated,
    jsonb_array_length(ranked_models_list) as ranked,
    selected_model,
    fallback_used,
    status
FROM model_objects
ORDER BY created_at DESC
LIMIT 10;
```

### Analyze Elimination Patterns

```sql
-- Count elimination reasons
SELECT 
    elem->>'reason' as reason,
    COUNT(*) as count
FROM model_objects,
     jsonb_array_elements(eliminated_models) as elem
GROUP BY elem->>'reason'
ORDER BY count DESC;
```

### Model Success Rates

```sql
-- Success rate by model
SELECT 
    selected_model,
    COUNT(*) as attempts,
    SUM(CASE WHEN status = 'TERMINATED' THEN 1 ELSE 0 END) as successes,
    ROUND(
        100.0 * SUM(CASE WHEN status = 'TERMINATED' THEN 1 ELSE 0 END) / COUNT(*),
        2
    ) as success_rate_pct
FROM model_objects
WHERE selected_model IS NOT NULL
GROUP BY selected_model
ORDER BY attempts DESC;
```

### Fallback Usage

```sql
-- Fallback statistics
SELECT 
    fallback_used,
    COUNT(*) as count,
    AVG(latency) as avg_latency,
    AVG(jsonb_array_length(models_attempted)) as avg_attempts
FROM model_objects
WHERE status = 'TERMINATED'
GROUP BY fallback_used;
```

---

## 📊 Dynamic Model Registration (CRUD Operations)

### Overview

The system supports **dynamic model registration** via API endpoint. Newly registered models:

✅ **Immediately usable** - No restart required  
✅ **Auto-participate** in similarity search, Top-K selection, Decision Agent filters, scoring, and fallback  
✅ **Persist across restarts** - Stored in PostgreSQL  
✅ **Generate embeddings** - Capability vectors auto-generated from metadata  

---

### Quick CRUD Reference

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         CRUD OPERATIONS                                  │
├──────────────┬──────────────────┬──────────────────┬────────────────────┤
│  Operation   │  API Endpoint    │  What It Does    │  Result            │
├──────────────┼──────────────────┼──────────────────┼────────────────────┤
│              │ POST             │ • Validates input│ Model immediately  │
│  ➕ CREATE   │ /models/register │ • Stores in DB   │ available for      │
│              │                  │ • Creates embed  │ inference ✅        │
├──────────────┼──────────────────┼──────────────────┼────────────────────┤
│              │ GET              │ • Queries DB     │ Returns list of    │
│  📖 READ     │ /models/list     │ • Converts time  │ all models with    │
│              │                  │   to IST         │ details 📋          │
├──────────────┼──────────────────┼──────────────────┼────────────────────┤
│              │ POST             │ • Sets inactive  │ Model excluded     │
│  ✏️ UPDATE   │ /models/{id}     │ • Keeps data     │ from selection     │
│              │ /deactivate      │ • Reversible     │ (can reactivate) ⏸️ │
├──────────────┼──────────────────┼──────────────────┼────────────────────┤
│              │ DELETE           │ • Removes from DB│ Permanently gone   │
│  🗑️ DELETE   │ /models/{id}     │ • Deletes embed  │ (cannot undo) ⚠️    │
│              │                  │ • Clears tracker │                    │
└──────────────┴──────────────────┴──────────────────┴────────────────────┘
```

---

### 1️⃣ CREATE - Register New Model

**API Endpoint:** `POST /models/register`

**Step 1:** User provides model name and endpoint  
**Step 2:** System validates input (unique name, valid URL)  
**Step 3:** System generates unique model_id (e.g., "custom-6a3f")  
**Step 4:** System creates 16-dimensional capability embedding  
**Step 5:** System stores model in PostgreSQL database  
**Step 6:** System adds embedding to `model_embeddings.json`  
**Step 7:** System initializes usage tracker in `usage_data.json`  
**Step 8:** System returns success response with model details  

**Result:** Model immediately available for inference ✅

**Request Body:**
```json
{
  "model_name": "Custom GPT-4 Mini",
  "model_endpoint": "https://api.example.com/v1/chat"
}
```

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/models/register" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "Custom GPT-4 Mini",
    "model_endpoint": "https://api.custom.ai/v1/chat"
  }'
```

**Response (Success - 201):**
```json
{
  "success": true,
  "message": "Model registered successfully",
  "model": {
    "model_id": "custom-6a3f",
    "model_name": "Custom GPT-4 Mini",
    "is_active": true,
    "created_at": "2025-12-27 10:30:45 IST"
  }
}
```

---

### 2️⃣ READ - List Models

**API Endpoint:** `GET /models/list`

**Step 1:** User requests model list (optional: include_inactive parameter)  
**Step 2:** System queries PostgreSQL database  
**Step 3:** System filters by active status (if requested)  
**Step 4:** System converts timestamps from UTC to IST  
**Step 5:** System formats response with all model details  
**Step 6:** System returns list of models with metadata  

**Result:** Complete model list with current status 📋

**cURL Examples:**
```bash
# List active models only
curl "http://localhost:8000/models/list"

# List all models (including inactive)
curl "http://localhost:8000/models/list?include_inactive=true"

# Get single model
curl "http://localhost:8000/models/custom-6a3f"
```

**Response:**
```json
{
  "models": [
    {
      "model_id": "custom-6a3f",
      "model_name": "Custom GPT-4 Mini",
      "is_active": true,
      "created_at": "2025-12-27 10:30:00 IST"
    },
    {
      "model_id": "llama-3.3-70b-versatile",
      "model_name": "Llama 3.3 70B",
      "is_active": true,
      "created_at": "2025-12-20 09:15:30 IST"
    }
  ],
  "total": 2
}
```

---

### 3️⃣ UPDATE - Deactivate Model

**API Endpoint:** `POST /models/{model_id}/deactivate`

**Step 1:** User provides model_id to deactivate  
**Step 2:** System finds model in PostgreSQL database  
**Step 3:** System sets `is_active = FALSE` in database  
**Step 4:** System updates `updated_at` timestamp  
**Step 5:** System updates metadata in `model_embeddings.json`  
**Step 6:** System returns confirmation response  

**Result:** Model excluded from selection (soft delete, data preserved) ⏸️

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/models/custom-6a3f/deactivate"
```

**Response:**
```json
{
  "message": "Model deactivated successfully",
  "model_id": "custom-6a3f",
  "is_active": false,
  "updated_at": "2025-12-27 15:45:00 IST"
}
```

---

### 4️⃣ DELETE - Remove Model Permanently

**API Endpoint:** `DELETE /models/{model_id}`

**Step 1:** User provides model_id to delete  
**Step 2:** System finds model in PostgreSQL database  
**Step 3:** System deletes record from database  
**Step 4:** System removes entry from `model_embeddings.json`  
**Step 5:** System removes entry from `usage_data.json`  
**Step 6:** System returns deletion confirmation  

**Result:** Model permanently removed (cannot be recovered) 🗑️ ⚠️

**cURL Example:**
```bash
curl -X DELETE "http://localhost:8000/models/custom-6a3f"
```

**Response:**
```json
{
  "message": "Model deleted successfully",
  "model_id": "custom-6a3f"
}
```

---

### Storage Impact Summary

```
                  WHAT GETS MODIFIED IN EACH OPERATION?
                  
┌─────────────────────────────────────────────────────────────────┐
│ Storage Layer    │  CREATE  │  READ  │  UPDATE  │  DELETE       │
├──────────────────┼──────────┼────────┼──────────┼───────────────┤
│ PostgreSQL DB    │    ✅     │   ⚪    │    ✅     │      ❌       │
│ Embeddings JSON  │    ✅     │   ⚪    │    ✅     │      ❌       │
│ Usage Tracker    │    ✅     │   ⚪    │    ⚪     │      ❌       │
│ Performance Data │    ⚪     │   ⚪    │    ⚪     │      ⚪       │
└──────────────────┴──────────┴────────┴──────────┴───────────────┘

Legend:  ✅ Modified   ⚪ No Change   ❌ Deleted
```

---

### Setup & Usage

1. **Initialize database:**
```bash
python model_registration/init_model_db.py
```

2. **Register a model:**
```bash
curl -X POST http://localhost:8000/models/register \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "Claude 3 Sonnet",
    "model_endpoint": "https://api.anthropic.com/v1/messages"
  }'
```

3. **View all models:**
```bash
curl "http://localhost:8000/models/list"
```

4. **Deactivate a model:**
```bash
curl -X POST "http://localhost:8000/models/custom-6a3f/deactivate"
```

5. **Delete permanently:**
```bash
curl -X DELETE "http://localhost:8000/models/custom-6a3f"
```

**Model immediately participates in:**
- Similarity search (Top-K selection)
- Decision Agent (all 6 filters)
- Performance scoring
- Fallback execution

See interactive API docs at `http://localhost:8000/docs` for full reference.

---

## 🛠️ Extending the System (Advanced)

### Adding Custom Elimination Filters

```python
# In decision_agent/elimination.py
def filter_by_custom_constraint(self, candidates, custom_param):
    remaining = []
    eliminated = []
    
    for candidate in candidates:
        if meets_custom_constraint(candidate, custom_param):
            remaining.append(candidate)
        else:
            eliminated.append({
                "model_id": candidate["model_id"],
                "reason": f"Custom constraint not met: {custom_param}"
            })
    
    return remaining, eliminated
```

### Integrating Vector Database

Currently using in-memory embeddings. To use a vector DB:

1. **Create adapter** (`embeddings/vector_db_adapter.py`):
```python
class VectorDBAdapter:
    def __init__(self, connection_string):
        self.client = VectorDBClient(connection_string)
    
    def similarity_search(self, query_embedding, k=5):
        return self.client.search(query_embedding, top_k=k)
```

2. **Update SimilaritySearch**:
```python
class SimilaritySearch:
    def __init__(self, use_vector_db=False):
        if use_vector_db:
            self.backend = VectorDBAdapter(os.getenv("VECTOR_DB_URL"))
        else:
            self.backend = ModelEmbeddingStore()
```

---

## 🐛 Troubleshooting

### Issue: No models pass elimination filters

**Solution**: Lower thresholds or check constraints
```python
constraints = {
    "min_capability_threshold": 0.2,  # Lower from 0.3
    "max_latency_ms": None,           # Remove latency constraint
}
```

### Issue: Similarity search returns irrelevant models

**Solution**: Tune keyword mappings in `similarity_search.py`
```python
self.keyword_mappings["coding"] = [
    "code", "python", "javascript", "algorithm",
    # Add more specific keywords
]
```

### Issue: Performance scores too close together

**Solution**: Adjust scoring weights to emphasize differences
```python
scoring_weights = {
    "weight_task_alignment": 0.50,  # Increase emphasis
    "weight_reliability": 0.30,
    "weight_quality": 0.15,
    "weight_speed": 0.03,
    "weight_cost": 0.02
}
```

---

## 📝 License

MIT License

---

## 🙋 Support

For questions or issues:
1. Check the architecture flow diagram above
2. Review PostgreSQL schema for tracking fields
3. Test embedding system independently
4. Verify Decision Agent logic with mock data
5. Check logs for elimination filter statistics

**System works without PostgreSQL** - tracking will be skipped but inference continues normally.

