# OmInsights Context Engine

> **Version:** 2.0.0 (Pivot)  
> **Tech Stack:** Python 3.11, FastAPI, LangChain, Redis, MongoDB  
> **Port:** 8000  
> **Status:** Production Ready

---

## What This Is

The Context Engine is the **intelligent brain** of OmInsights. It's not just a query processor - it's a smart assistant that:

- **Remembers everything** - Continuous memory across sessions
- **Gets smarter over time** - Cache hit rate increases with usage
- **Routes intelligently** - Cache → Memory → Full pipeline
- **Compresses without losing** - Intelligent summarization preserves key facts
- **Orchestrates tools** - Selects and executes the right tools for each query

**One sentence:** "The genius assistant who has read everything, remembers every conversation, and gets faster the more you use it."

---

## Architecture Overview

### The 4-Phase Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                    INTELLIGENT QUERY PIPELINE                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  PHASE 0: INTELLIGENT ROUTER (NEW)                                  │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ Query arrives → Generate embedding → Score tiers             │   │
│  │                                                              │   │
│  │ TIER 1: Query Cache (0.95 threshold)                         │   │
│  │ └─ Hit? Return instantly (~5ms)                              │   │
│  │                                                              │   │
│  │ TIER 2: Memory Synthesis (Phase 2)                           │   │
│  │ └─ Hit? Light LLM synthesis (~100ms)                         │   │
│  │                                                              │   │
│  │ TIER 3: Full Pipeline                                        │   │
│  │ └─ Continue to Phase 1                                       │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                       │
│                              ▼                                       │
│  PHASE 1: PRE-LLM                                                   │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ 1. Load session memory (Redis) - parallel                    │   │
│  │ 2. Load user document context (MongoDB) - parallel           │   │
│  │ 3. Retrieve relevant past context (semantic search)          │   │
│  │ 4. Get available tools (MCP Server)                          │   │
│  │ 5. Execute selected tools                                    │   │
│  │ 6. Build prompt (SmartContextManager)                        │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                       │
│                              ▼                                       │
│  PHASE 2: LLM CALL                                                  │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ • System prompt with user context                            │   │
│  │ • Conversation history (compressed if needed)                │   │
│  │ • Tool results                                               │   │
│  │ • User query                                                 │   │
│  │ → Generate response                                          │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                       │
│                              ▼                                       │
│  PHASE 3: POST-LLM (async, non-blocking)                            │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ 1. Save to session memory → Redis                            │   │
│  │ 2. Update rolling summary (every 5 turns)                    │   │
│  │ 3. Intelligent compression (when budget exceeded)            │   │
│  │ 4. Update query cache (for future hits)                      │   │
│  │ 5. Store query result → MongoDB                              │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Why this architecture:**
- User gets response fast (POST-LLM is fire-and-forget)
- Intelligent routing skips expensive LLM calls when possible
- Clean separation of concerns
- Each phase is testable independently

---

## Core Components

### 1. Intelligent Query Router (NEW)

Routes queries through intelligence tiers with quality verification.

```
┌─────────────────────────────────────────────────────────────────┐
│                    QUERY ROUTER FLOW                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Query → Generate Embedding                                      │
│              │                                                   │
│              ▼                                                   │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ TIER 1: Cache Lookup                                     │   │
│  │                                                          │   │
│  │ Step 1: Semantic search in cache                         │   │
│  │         Find top match, get similarity score             │   │
│  │                                                          │   │
│  │ Step 2: If similarity > 0.99                             │   │
│  │         └─ Return cached (skip gate, near-exact)         │   │
│  │                                                          │   │
│  │ Step 3: If similarity > 0.90                             │   │
│  │         └─ LLM Quality Gate                              │   │
│  │            "Is cached answer relevant to new query?"     │   │
│  │            Returns score 0-10                            │   │
│  │                                                          │   │
│  │ Step 4: If quality ≥ 8 → Return cached ✓                 │   │
│  │         Else → Continue to Tier 3                        │   │
│  └─────────────────────────────────────────────────────────┘   │
│              │                                                   │
│              ▼                                                   │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ TIER 3: Full Pipeline (PRE-LLM → LLM → POST-LLM)        │   │
│  │         After response, update cache for future hits     │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

**Router Configuration:**

| Parameter | Value | Why |
|-----------|-------|-----|
| `similarity_threshold` | 0.90 | Lower because quality gate catches false positives |
| `skip_gate_threshold` | 0.99 | Near-exact match, safe to skip verification |
| `quality_threshold` | 8/10 | High bar for professional accuracy |
| `gate_model` | Claude Haiku | Fast (~200ms), cheap |

**Quality Gate Prompt:**
```
Rate relevance of cached answer to new query (0-10):
- 10: Perfect match, fully addresses query
- 8-9: Good match, mostly relevant  
- 4-7: Partial match, misses key aspects
- 0-3: Poor/misleading

CACHED: "{cached_query}" → "{cached_answer}"
NEW: "{new_query}"

Return ONLY a number.
```

**Code Location:** `context_engine/service/query_router.py`

### 2. Memory System

Four layers of memory for different purposes:

```
┌─────────────────────────────────────────────────────────────┐
│  LAYER 1: Immediate Context                                  │
│  • Last 5-10 queries in current session                     │
│  • Full detail, no compression                              │
│  • "What about the second case you found?"                  │
├─────────────────────────────────────────────────────────────┤
│  LAYER 2: Recent Memory (7 days)                            │
│  • Lightly compressed (key facts + results)                 │
│  • Semantically retrieved when relevant                     │
│  • "What was that limitation period from Tuesday?"          │
├─────────────────────────────────────────────────────────────┤
│  LAYER 3: Long-Term Memory                                  │
│  • Heavily compressed summaries                             │
│  • Retrieved only when highly relevant                      │
│  • "You researched property disputes 3 months ago..."       │
├─────────────────────────────────────────────────────────────┤
│  LAYER 4: Query Cache (NEW)                                 │
│  • Exact/semantic matches to past queries                   │
│  • Full response cached, 24h TTL                            │
│  • "What's limitation for property suits?" → Instant        │
└─────────────────────────────────────────────────────────────┘
```

**Code Location:** `context_engine/memory/`

### 3. Intelligent Memory Compressor

Compresses conversation history without losing key information:

- **Entity extraction:** Names, dates, facts preserved
- **LLM summarization:** Extractive summaries that keep entities
- **Configurable targets:** Default 40% reduction
- **Graceful fallback:** Works even if LLM fails

**Code Location:** `context_engine/memory/intelligent_compressor.py`

### 4. Adaptive Memory Strategy

Automatically selects optimal storage:

| Conversation Length | Storage | Why |
|---------------------|---------|-----|
| < 5 turns | In-memory | Speed |
| ≥ 5 turns | Redis | Persistence |

Auto-migrates when threshold crossed.

**Code Location:** `context_engine/memory/adaptive_memory_strategy.py`

### 5. Smart Context Manager

Builds optimal prompts within token budget:

- **Relevance ranking:** Reranker for semantic relevance
- **Prioritization:** Recent > Relevant historical > Tool results > Summaries
- **Token counting:** Tiktoken for accurate counts
- **Graceful truncation:** Never exceeds budget

**Code Location:** `context_engine/fusion/smart_context_manager.py`

### 6. Persistence Coordinator

Handles all POST-LLM writes asynchronously:

- Session memory → Redis
- Rolling summary → Session metadata (every 5 turns)
- Compression → When token budget exceeded
- Query cache → For future cache hits
- User intent summary → MongoDB

**Code Location:** `context_engine/memory/persistence_coordinator.py`

### 7. Caching Layer

| Cache Type | Purpose | TTL |
|------------|---------|-----|
| Query cache | Cached Q&A pairs | 24h |
| Tool cache | Tool execution results | 5 min |
| Semantic cache | Similar query detection | 10 min |

**Code Location:** `context_engine/cache/`

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/v1/query` | Process user query |
| POST | `/v1/query/stream` | Streaming response |
| GET | `/v1/queries/recent` | Get recent queries |
| GET | `/v1/session/{session_id}` | Get session history |
| DELETE | `/v1/session/{session_id}` | Clear session |
| GET | `/health` | Health check |

### Query Request

```json
{
  "user_id": "user_abc123",
  "query": "What's the limitation period for property suits?",
  "tools": ["document_search", "statute_lookup"],
  "session_id": "optional_session_id"
}
```

### Query Response

```json
{
  "query_id": "query_def456",
  "response": "The limitation period for property suits is...",
  "tools_used": ["document_search", "statute_lookup"],
  "route": "full_pipeline",
  "latency_ms": 2300,
  "cache_hit": false
}
```

---

## Project Structure

```
om-insights-context-engine/
├── context_engine/
│   ├── app.py                      # FastAPI application
│   ├── handler.py                  # AWS Lambda handler
│   │
│   ├── service/
│   │   ├── context_engine_service.py  # Main orchestration (PRE/LLM/POST)
│   │   └── query_router.py            # NEW: Tiered routing
│   │
│   ├── memory/
│   │   ├── session_memory/            # Redis session storage
│   │   ├── adaptive_memory_strategy.py # Smart storage selection
│   │   ├── intelligent_compressor.py   # Entity-preserving compression
│   │   ├── context_loader.py          # Context loading
│   │   ├── parallel_context_loader.py # Parallel loading
│   │   ├── persistence_coordinator.py # POST-LLM persistence
│   │   └── langchain_history_adapter.py
│   │
│   ├── fusion/
│   │   ├── smart_context_manager.py   # Token budget management
│   │   ├── prompt_builder.py          # Prompt construction
│   │   └── message_builder.py         # Message formatting
│   │
│   ├── cache/
│   │   ├── query_cache.py             # NEW: Q&A cache
│   │   ├── semantic_cache.py          # Query similarity
│   │   ├── mcp_tool_cache.py          # Tool results
│   │   └── cache_interceptor.py       # Cache middleware
│   │
│   ├── agents/
│   │   ├── summarizer_agent.py        # Conversation summary
│   │   └── compression_agent.py       # Memory compression
│   │
│   ├── client/
│   │   └── mcp/                       # MCP Server client
│   │
│   ├── models/                        # Request/response models
│   ├── config/                        # Configuration
│   ├── di/                            # Dependency injection
│   ├── exceptions/                    # Error handling
│   ├── observability/                 # Telemetry
│   └── metrics/                       # Performance tracking
│
├── shared_layer/                      # Shared utilities
├── requirements.txt
└── pyproject.toml
```

---

## Configuration

### Environment Variables

```bash
# MCP Server
MCP_SERVER_URL=http://localhost:8001

# Redis (Session Memory + Cache)
REDIS_URL=redis://localhost:6379

# MongoDB (Query Results + User Data)
MONGODB_URI=mongodb+srv://...
MONGODB_DATABASE=ominsights

# LLM Provider
LLM_PROVIDER=bedrock
BEDROCK_REGION=ap-south-1
# Or: OPENAI_API_KEY=sk-xxx

# Embeddings (for semantic search)
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

---

## Metrics Tracked

| Metric | Purpose |
|--------|---------|
| `query_route` | Which tier: cache_hit, cache_rejected, full_pipeline |
| `cache_hit_rate` | % queries served from cache |
| `quality_gate_pass_rate` | % cache hits that pass quality check |
| `quality_scores` | Distribution of quality gate scores |
| `latency_by_route` | p50, p95, p99 per tier |
| `compression_ratio` | Memory compression effectiveness |
| `token_usage` | LLM token consumption |

---

## Running Locally

```bash
cd om-insights-context-engine
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Set environment variables
source set_env.sh

# Start (MCP Server should be running on 8001)
uvicorn context_engine.app:app --host 0.0.0.0 --port 8000 --reload
```

---

## Related Services

| Service | Relationship |
|---------|--------------|
| **Admin Portal** | Sends queries here directly |
| **MCP Server** | Tool execution (sidecar deployment) |
| **Business Service** | Reads user data, no direct calls |
| **MongoDB** | Reads docs, writes queries |

---

## Key Files for Understanding

1. `service/context_engine_service.py` - PRE-LLM / LLM / POST-LLM orchestration
2. `service/query_router.py` - Tiered routing logic (NEW)
3. `memory/intelligent_compressor.py` - How compression works
4. `memory/adaptive_memory_strategy.py` - Storage selection
5. `fusion/smart_context_manager.py` - Token budget management
6. `memory/persistence_coordinator.py` - POST-LLM persistence
7. `cache/query_cache.py` - Query caching (NEW)
