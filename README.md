# OmInsights Context Engine

A FastAPI-based MCP (Model Context Protocol) client service that provides intelligent context retrieval, memory management, and AI-powered response generation for conversational applications.

## Overview

The Context Engine is a production-ready service that orchestrates complex AI workflows by:
- Managing multi-turn conversation context with intelligent memory compression
- Integrating with MCP servers to dynamically execute tools and retrieve data
- Synthesizing responses using LLMs (OpenAI, AWS Bedrock) with full conversation history
- Providing session-scoped and long-term business memory storage
- Optimizing performance through parallel context loading and semantic caching

## Key Features

### 🚀 Performance Optimization
- **Parallel Context Loading**: Concurrent loading of session memory, business summaries, and prefetched data to reduce latency
- **Smart Context Window Management**: Intelligent context optimization with token budget enforcement and relevance ranking
- **Semantic Caching**: Embedding-based cache for similar queries (>92% similarity threshold)
- **MCP Tool Result Caching**: Deduplication of identical tool calls with configurable TTL
- **Intelligent Memory Compression**: Reduces token usage by 40%+ while preserving context quality

### 💾 Memory Management
- **Session Memory**: Short-term conversation history with Redis or in-memory storage
- **Business Memory**: Long-term summaries stored in MongoDB for persistent context
- **Adaptive Memory Strategy**: Automatic selection and migration between storage backends based on conversation characteristics (turn count and age)
  - Short conversations (< 5 turns): Use in-memory storage for speed
  - Long conversations (≥ 5 turns): Use Redis for persistence and durability
  - Automatic migration when threshold is crossed
  - Configurable turn threshold and archiving policies
- **Intelligent Memory Compression**: Reduces token usage by 40%+ while preserving context quality
  - Entity extraction and preservation (names, dates, numbers, facts)
  - Recent message protection (last N messages kept in full)
  - Triggered automatically at 80% token budget
  - Extractive summarization using LLM
  - Configurable compression targets and thresholds
- **Entity Preservation**: Extractive summarization that maintains key facts, names, and dates
- **Smart Context Window Management**: Intelligent context optimization with token budget enforcement
  - Relevance ranking using reranker or recency-based scoring
  - Recent message prioritization (always preserved)
  - Tool result truncation for large outputs
  - Summary and resource inclusion when space permits
  - Never exceeds configured token limits

### 🔧 MCP Integration
- **Dynamic Tool Loading**: Automatically discovers and loads MCP server tools
- **Intelligent Tool Selection**: LLM-powered tool selection based on query intent
- **Tool Result Synthesis**: Merges tool outputs with conversation context
- **Error Handling**: Graceful degradation when tools fail or timeout

### 🤖 LLM Integration
- **Multi-Provider Support**: OpenAI, AWS Bedrock, and LangChain-compatible models
- **Context-Aware Prompts**: Async prompt assembly with smart context optimization
- **Token Budget Management**: Intelligent context window optimization with relevance ranking
- **Recent Message Prioritization**: Always preserves most recent messages for context continuity
- **Streaming Responses**: Server-Sent Events (SSE) for real-time response streaming with graceful error handling

### 📊 Observability & Metrics
- **Performance Metrics API**: Real-time metrics endpoint with configurable time windows
  - Request volume and cache hit rates
  - Response time percentiles (p95, p99) for SLA monitoring
  - Stage-by-stage timing breakdowns (cache, memory, tools, LLM, persistence)
  - Token savings and compression ratio tracking
  - Redis-backed metrics storage with automatic cleanup
- **Langfuse Integration**: Comprehensive LLM tracing and observability
- **Structured Logging**: Detailed request lifecycle logging with trace IDs
- **AWS Lambda Powertools**: Production-ready logging and tracing

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Handler                          │
│              /v1/context-engine (Standard)                   │
│              /v1/context-engine/stream (SSE)                 │
│              /v1/metrics (Performance Metrics)               │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              ContextEngineService                            │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Parallel Context Loading (Optional)                 │   │
│  │  • Session Memory (Redis/In-Memory)                  │   │
│  │  • Business Summaries (MongoDB)                      │   │
│  │  • Prefetched Context (Predictive)                   │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Memory Coordinator                                   │   │
│  │  • Adaptive Store Selection (In-Memory ↔ Redis)     │   │
│  │  • Automatic Migration on Threshold                  │   │
│  │  • Load/Save Session Context                         │   │
│  │  • Intelligent Compression (Optional)                │   │
│  │  • Entity Extraction & Preservation                  │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  MCP Client                                           │   │
│  │  • Tool Discovery & Loading                          │   │
│  │  • Tool Selection (LLM-powered)                      │   │
│  │  • Tool Execution with Caching                       │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Prompt Builder (Async)                              │   │
│  │  • Smart Context Optimization (Optional)             │   │
│  │  • Token Budget Enforcement                          │   │
│  │  • Relevance Ranking                                 │   │
│  │  • Context Assembly                                   │   │
│  │  • History Integration                               │   │
│  │  • Tool Result Synthesis                             │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  LLM Invocation                                       │   │
│  │  • OpenAI / Bedrock                                   │   │
│  │  • Standard: invoke() → Full Response                │   │
│  │  • Streaming: astream() → Chunk Generator            │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Streaming Handler (SSE Mode Only)                   │   │
│  │  • Async chunk streaming to client                   │   │
│  │  • Full response collection for memory               │   │
│  │  • Error handling & client disconnect                │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Performance Metrics (Optional)                      │   │
│  │  • Request timing tracking                           │   │
│  │  • Cache statistics                                  │   │
│  │  • Token usage monitoring                            │   │
│  │  • Percentile calculations (p95, p99)                │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- **Python**: 3.11 or higher
- **uv**: Fast Python package manager ([installation guide](https://docs.astral.sh/uv/getting-started/installation/))
- **Redis/Valkey**: For session memory caching (optional, falls back to in-memory)
- **MongoDB**: For long-term business summaries (optional)
- **MCP Servers**: One or more MCP servers to integrate with
- **Docker & Docker Compose**: For running E2E tests with real services (optional, for testing only)

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd om-insights-mcp-servers
```

2. **Install dependencies using uv**
```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install project dependencies
uv pip install -r requirements.txt

# Or using pyproject.toml (includes all dependencies)
uv sync

# Dependencies include:
# - FastAPI & Uvicorn (web framework)
# - LangChain & LangGraph (LLM orchestration)
# - MCP client libraries (Model Context Protocol)
# - pytest & hypothesis (testing framework)
# - pymongo & redis (database clients)
# - AWS SDK (boto3) for cloud services
# - Langfuse (observability)
```

3. **Set up environment variables**
```bash
# Copy and edit the environment setup script
cp set_env.sh .env
source set_env.sh

# Required environment variables:
export OPENAI_API_KEY="your-openai-api-key"
export MONGODB_URI="mongodb://localhost:27017"  # Optional
export REDIS_HOST="localhost"  # Optional
export REDIS_PORT="6379"  # Optional
```

4. **Configure the application**

Edit `context_engine/config/context_engine_config.yaml`:

```yaml
# Enable parallel loading for better performance
performance:
  parallel_loading:
    enabled: true
    timeout: 2.0  # seconds

# Configure caching
caching:
  semantic_cache:
    enabled: true
    similarity_threshold: 0.92
    ttl_seconds: 3600
  
  tool_cache:
    enabled: true
    default_ttl: 300
    tool_specific_ttl:
      database_query: 600
      api_call: 180

# Memory compression settings
memory_compression:
  enabled: true
  token_threshold: 0.8  # Trigger compression at 80% of token budget
  compression_target: 0.6  # Target 60% of original size (40% reduction)
  keep_recent_messages: 3  # Always preserve last 3 messages in full
  encoding_name: "cl100k_base"  # Tiktoken encoding for token counting

# Smart context window management
context_optimization:
  enabled: true
  max_tokens: 4000  # Maximum tokens in optimized context
  recent_message_count: 3  # Number of recent messages to always preserve
  reranker_enabled: false  # Use semantic reranking (requires reranker model)
```

### Running the Application

**Development mode with auto-reload:**
```bash
uvicorn context_engine.app:app --reload --host 0.0.0.0 --port 8000
```

**Production mode:**
```bash
uvicorn context_engine.app:app --host 0.0.0.0 --port 8000 --workers 4
```

The API will be available at `http://localhost:8000`

### API Documentation

Once running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## API Endpoints

### POST /v1/context-engine

Main endpoint for processing requests with full context management.

**Request Body:**
```json
{
  "query": "What were our sales last quarter?",
  "business_id": "acme-corp",
  "session_id": "user-123-session",
  "conversation_id": "conv-456",
  "data_type": "sales",
  "debug": false
}
```

**Response:**
```json
{
  "response": "Based on the sales data, your Q4 revenue was $2.5M...",
  "response_mode": "standard",
  "debug_logs": []
}
```

**Features:**
- Parallel loading of session memory and business summaries
- Semantic caching for similar queries
- MCP tool execution with result caching
- Intelligent memory compression
- Long-term summary updates

### POST /v1/context-engine/stream

Streaming endpoint for real-time response generation using Server-Sent Events (SSE).

**Request Body:**
```json
{
  "query": "Explain our quarterly performance trends",
  "business_id": "acme-corp",
  "session_id": "user-123-session",
  "conversation_id": "conv-456",
  "data_type": "sales",
  "debug": false
}
```

**Response Format (SSE):**
```
data: Based on
data:  the sales
data:  data, your
data:  Q4 revenue
data:  was $2.5M
data: ...
data: [DONE]
```

**Features:**
- Real-time response streaming as LLM generates text
- Server-Sent Events (SSE) protocol for browser compatibility
- Graceful handling of client disconnects
- Full response collection for memory persistence
- Error recovery with partial response preservation
- Same context management as standard endpoint

**Client Example (JavaScript):**
```javascript
const eventSource = new EventSource('/v1/context-engine/stream', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    query: "What were our sales last quarter?",
    session_id: "user-123-session"
  })
});

eventSource.onmessage = (event) => {
  if (event.data === '[DONE]') {
    eventSource.close();
    return;
  }
  
  if (event.data.startsWith('[ERROR:')) {
    console.error('Stream error:', event.data);
    eventSource.close();
    return;
  }
  
  // Append chunk to UI
  appendToResponse(event.data);
};

eventSource.onerror = (error) => {
  console.error('SSE error:', error);
  eventSource.close();
};
```

**Client Example (Python):**
```python
import requests
import json

response = requests.post(
    'http://localhost:8000/v1/context-engine/stream',
    json={
        'query': 'What were our sales last quarter?',
        'session_id': 'user-123-session'
    },
    stream=True
)

for line in response.iter_lines():
    if line:
        # SSE format: "data: <content>"
        if line.startswith(b'data: '):
            chunk = line[6:].decode('utf-8')
            
            if chunk == '[DONE]':
                break
            elif chunk.startswith('[ERROR:'):
                print(f"Error: {chunk}")
                break
            else:
                print(chunk, end='', flush=True)
```

### GET /v1/metrics

Performance metrics endpoint for monitoring and observability.

**Query Parameters:**
- `hours` (optional): Time window in hours (default: 1, max: 24)

**Request:**
```bash
GET /v1/metrics?hours=6
```

**Response:**
```json
{
  "success": true,
  "time_window_hours": 6,
  "metrics": {
    "total_requests": 1250,
    "cache_hit_rate": 0.42,
    "avg_response_time": 0.385,
    "p95_response_time": 0.892,
    "p99_response_time": 1.245,
    "stage_timings": {
      "cache_check_time": 0.012,
      "memory_load_time": 0.045,
      "tool_execution_time": 0.156,
      "context_optimization_time": 0.023,
      "llm_time": 0.134,
      "persistence_time": 0.015
    },
    "token_savings": 45230,
    "compression_ratio": 0.58,
    "timestamp": "2024-01-15T10:30:00Z"
  },
  "trace_id": "abc-123-def"
}
```

**Error Response (Metrics Disabled):**
```json
{
  "success": false,
  "error": "Metrics collection is not enabled",
  "trace_id": "abc-123-def"
}
```

**Features:**
- Aggregated performance metrics over configurable time windows
- Cache hit rate tracking for semantic and tool caches
- Response time percentiles (p95, p99) for SLA monitoring
- Stage-by-stage timing breakdowns for bottleneck identification
- Token savings from compression and caching
- Average compression ratio across all requests

**Use Cases:**
- Performance monitoring and alerting
- Capacity planning and optimization
- Cache effectiveness analysis
- Cost optimization through token usage tracking
- SLA compliance verification

**Configuration:**

Metrics collection must be enabled in the dependency injection container. Add to your container configuration:

```python
from context_engine.metrics.performance_metrics import PerformanceMetrics

# In your container setup
container.performance_metrics = providers.Singleton(
    PerformanceMetrics,
    redis_client=container.redis_client,
    retention_hours=24
)
```

Or configure in YAML:
```yaml
metrics:
  enabled: true
  retention_hours: 24  # How long to keep metrics data
  redis_prefix: "metrics"
```

### GET /health

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### GET /version

Version information endpoint.

**Response:**
```json
{
  "version": "1.0.0",
  "build": "abc123"
}
```

## External Dependencies

### MCP Servers

The Context Engine integrates with MCP (Model Context Protocol) servers to execute tools and retrieve data.

**Setup:**
1. Install and configure MCP servers (e.g., database, filesystem, API servers)
2. Configure server connections in `context_engine/config/context_engine_config.yaml`
3. The service will automatically discover and load available tools

**Example MCP Server Configuration:**
```yaml
mcp_servers:
  - name: "database-server"
    transport: "stdio"
    command: "python"
    args: ["-m", "mcp_server_database"]
  
  - name: "filesystem-server"
    transport: "stdio"
    command: "python"
    args: ["-m", "mcp_server_filesystem"]
```

### MongoDB (Optional)

Used for storing long-term business summaries and conversation context.

**Setup for Production:**
```bash
# Using Docker
docker run -d -p 27017:27017 --name mongodb mongo:latest

# Or install locally
# See: https://docs.mongodb.com/manual/installation/
```

**Setup for E2E Testing:**
```bash
# Use docker-compose.test.yml (includes MongoDB + Redis)
docker-compose -f docker-compose.test.yml up -d

# This starts MongoDB 7.0 with:
# - Port: 27017
# - Database: context_engine_test
# - Credentials: test_user / test_password
# - Health checks enabled
```

**Configuration:**
```yaml
mongodb:
  uri: "mongodb://localhost:27017"
  database: "context_engine"
  collection: "business_summaries"
```

**Schema:**
- `business_id`: String - Business identifier
- `data_type`: String - Type of data (e.g., "sales", "support")
- `summaries`: Object - Key-value pairs of summary data
- `updated_at`: DateTime - Last update timestamp

**Testing with MongoDB:**
The E2E test suite uses real MongoDB to validate:
- Conversation persistence across requests
- Business summary updates
- Long-term memory storage
- Document queries and updates
- Connection failure handling

**Inspecting Test Data:**
```bash
# Connect to test database
docker exec -it context_engine_test_mongodb mongosh \
  -u test_user -p test_password --authenticationDatabase admin

# View collections
use context_engine_test
show collections

# Query sessions
db.sessions.find().pretty()

# Query summaries
db.summaries.find().pretty()

# Clean test data
db.sessions.deleteMany({})
db.summaries.deleteMany({})
```

See [E2E_TEST_ENVIRONMENT.md](E2E_TEST_ENVIRONMENT.md) for detailed testing setup.

### Redis/Valkey (Optional)

Used for session memory caching and semantic cache storage.

**Setup for Production:**
```bash
# Using Docker (Redis)
docker run -d -p 6379:6379 --name redis redis:latest

# Or using Valkey (Redis-compatible)
docker run -d -p 6379:6379 --name valkey valkey/valkey:latest
```

**Setup for E2E Testing:**
```bash
# Use docker-compose.test.yml (includes MongoDB + Redis)
docker-compose -f docker-compose.test.yml up -d

# This starts:
# - MongoDB 7.0 on port 27017 (with test credentials)
# - Valkey 7.2 on port 6379 (Redis-compatible)
# - Health checks to ensure services are ready
```

**Configuration:**
```yaml
redis:
  host: "localhost"
  port: 6379
  db: 0
  password: null  # Optional
  ssl: false
```

**Fallback:** If Redis is unavailable, the service automatically falls back to in-memory storage.

**Testing with Redis:**
The E2E test suite uses real Redis to validate:
- Session memory persistence across requests
- Cache hit/miss behavior
- TTL expiration
- Concurrent access patterns
- Fallback to in-memory on connection failure

See [E2E_TEST_ENVIRONMENT.md](E2E_TEST_ENVIRONMENT.md) for detailed testing setup.

### AWS Services (Optional)

#### AWS Bedrock
Used for LLM embeddings and inference.

**Setup:**
1. Configure AWS credentials (`~/.aws/credentials` or environment variables)
2. Enable Bedrock in your AWS region
3. Request access to desired models (e.g., Claude, Titan)

**Configuration:**
```yaml
aws:
  region: "us-east-1"
  bedrock:
    model_id: "anthropic.claude-v2"
    embeddings_model: "amazon.titan-embed-text-v1"
```

#### DynamoDB
Used for structured data storage.

**Configuration:**
```yaml
aws:
  dynamodb:
    table_name: "context-engine-data"
    region: "us-east-1"
```

#### S3
Used for file storage and resource loading.

**Configuration:**
```yaml
aws:
  s3:
    bucket_name: "context-engine-resources"
    region: "us-east-1"
```

### Langfuse (Optional)

Used for LLM observability, tracing, and monitoring.

**Setup:**
1. Sign up at [langfuse.com](https://langfuse.com)
2. Create a project and get API keys
3. Configure in environment variables

**Configuration:**
```bash
export LANGFUSE_PUBLIC_KEY="pk-..."
export LANGFUSE_SECRET_KEY="sk-..."
export LANGFUSE_HOST="https://cloud.langfuse.com"
```

**Features:**
- Request tracing with trace IDs
- LLM call monitoring
- Token usage tracking
- Performance analytics

## Testing

The Context Engine includes comprehensive test coverage for all features, including unit tests, integration tests, property-based tests, and end-to-end tests with real services. Understanding these tests is crucial for developers to grasp how each feature works and to make future enhancements.

### Test Types

1. **Unit Tests**: Test individual components in isolation with mocks
2. **Integration Tests**: Test component interactions with some mocks
3. **Property-Based Tests**: Use Hypothesis to verify properties across random inputs
4. **E2E Tests**: Test complete flows with real MongoDB, Redis, and LLM services

### Quick Test Commands

```bash
# Run all tests (unit + integration)
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest context_engine/tests/test_mcp_integration.py

# Run with coverage report
pytest --cov=context_engine --cov-report=html

# Run only E2E tests (requires Docker services)
pytest context_engine/tests/test_e2e_*.py -v

# Run property tests with statistics
pytest -v --hypothesis-show-statistics
```

### E2E Testing with Real Services

The project includes a comprehensive E2E test suite that uses **real services** (no mocks) to validate production-like scenarios.

**Prerequisites for E2E Tests:**
- Docker and Docker Compose installed
- OpenAI API key (or AWS Bedrock credentials)
- At least 2GB RAM available for Docker containers

**Quick Start:**
```bash
# 1. Start real services (MongoDB + Redis)
docker-compose -f docker-compose.test.yml up -d

# 2. Set API key
export OPENAI_API_KEY="your-api-key-here"

# 3. Run E2E tests
pytest context_engine/tests/test_e2e_*.py -v

# 4. Stop services when done
docker-compose -f docker-compose.test.yml down
```

**What E2E Tests Validate:**
- Complete request flow through all layers with real databases
- Multi-turn conversations with actual Redis persistence
- Real LLM API calls and response handling
- MongoDB document persistence and retrieval
- Streaming responses with real SSE protocol
- Error handling with actual service failures
- Cache behavior with real Redis operations
- Memory compression with actual token counting
- Performance metrics collection in Redis

**E2E Test Documentation:**
- Full guide: [context_engine/tests/E2E_TEST_README.md](context_engine/tests/E2E_TEST_README.md)
- Environment setup: [E2E_TEST_ENVIRONMENT.md](E2E_TEST_ENVIRONMENT.md)
- Test management script: `./scripts/test_env.sh`

**Using the Test Management Script:**
```bash
# Start services and wait for health
./scripts/test_env.sh start

# Check service status
./scripts/test_env.sh status

# View logs
./scripts/test_env.sh logs

# Run tests
./scripts/test_env.sh test

# Stop services
./scripts/test_env.sh stop

# Clean up everything
./scripts/test_env.sh clean
```

### Feature-Specific Testing Guide

Understanding each feature through its tests helps developers learn the system and make enhancements confidently.

#### 1. Semantic Caching Tests

**What it tests:** Embedding-based caching for similar queries

**Unit Tests:**
```bash
pytest context_engine/tests/test_semantic_cache_unit.py -v
```

**Key test scenarios:**
- Exact match returns cached response
- Similar queries (>92% similarity) return cached response
- Different queries cause cache miss
- TTL expiration removes stale entries
- LRU eviction when cache is full
- Redis fallback to in-memory on connection failure

**Property-Based Tests:**
```bash
pytest context_engine/tests/test_semantic_cache_properties.py -v
```

**Properties verified:**
- **Property 1**: Semantic cache returns equivalent responses for similar queries
- **Property 2**: Cache hit response time is <100ms
- **Property 3**: Cache miss stores result for future hits

**Learn from these tests:**
- How embedding similarity is calculated
- When cache hits vs misses occur
- How TTL and eviction work
- Fallback behavior when Redis is unavailable

#### 2. Intelligent Memory Compression Tests

**What it tests:** Token reduction while preserving context quality

**Unit Tests:**
```bash
pytest context_engine/tests/test_intelligent_compressor_unit.py -v
```

**Key test scenarios:**
- Entity extraction from messages (names, dates, numbers)
- Recent message preservation (last N messages kept in full)
- Compression trigger at 80% token budget
- Extractive summarization with entity preservation
- Token counting accuracy

**Property-Based Tests:**
```bash
pytest context_engine/tests/test_intelligent_compressor_properties.py -v
```

**Properties verified:**
- **Property 4**: Compression preserves context quality (entities maintained)
- **Property 5**: Compression achieves target ratio (40%+ reduction)

**Learn from these tests:**
- How entity extraction patterns work (regex for names, dates, etc.)
- When compression is triggered automatically
- How recent messages are protected from compression
- How extractive summarization preserves key information
- Token counting with tiktoken

**Example test to understand:**
```python
def test_entity_extraction_accuracy():
    """Shows how entities are extracted from conversation"""
    # Test extracts names, dates, numbers with context
    # Demonstrates regex patterns used
    # Shows filtering of common words
```

#### 3. MCP Tool Cache Tests

**What it tests:** Deduplication of identical tool calls

**Unit Tests:**
```bash
pytest context_engine/tests/test_mcp_tool_cache_unit.py -v
```

**Key test scenarios:**
- Identical tool calls return cached result
- Different arguments cause cache miss
- Tool-specific TTL configuration
- Error results are not cached
- Cache key generation from tool name and args

**Property-Based Tests:**
```bash
pytest context_engine/tests/test_mcp_tool_cache_properties.py -v
```

**Properties verified:**
- **Property 9**: Tool cache prevents redundant calls for identical inputs

**Learn from these tests:**
- How cache keys are generated deterministically
- When tool results are cached vs executed fresh
- How TTL varies by tool type
- Why errors aren't cached

#### 4. Parallel Context Loading Tests

**What it tests:** Concurrent loading of session memory and business summaries

**Unit Tests:**
```bash
pytest context_engine/tests/test_parallel_loading_unit.py -v
```

**Key test scenarios:**
- Concurrent execution of multiple loaders
- Timeout handling for slow operations
- Partial failure scenarios (one loader fails, others succeed)
- Error collection without blocking
- Load time tracking

**Property-Based Tests:**
```bash
pytest context_engine/tests/test_parallel_loading_properties.py -v
```

**Properties verified:**
- **Property 10**: Parallel loading completes faster than sequential
- **Property 6**: Prefetched data reduces latency for subsequent requests

**Learn from these tests:**
- How asyncio is used for concurrent operations
- Timeout configuration and handling
- Graceful degradation when some sources fail
- Performance benefits of parallel loading

**Example test to understand:**
```python
async def test_parallel_loading_speedup():
    """Demonstrates parallel loading is faster than sequential"""
    # Shows timing comparison
    # Illustrates concurrent execution
    # Proves latency reduction
```

#### 5. Smart Context Window Management Tests

**What it tests:** Intelligent context optimization within token budgets

**Unit Tests:**
```bash
pytest context_engine/tests/test_smart_context_manager_unit.py -v
```

**Key test scenarios:**
- Token budget never exceeded
- Recent messages always preserved
- Relevance ranking of historical messages
- Tool result truncation for large outputs
- Summary inclusion when space permits
- Resource prioritization

**Property-Based Tests:**
```bash
pytest context_engine/tests/test_smart_context_manager_properties.py -v
```

**Properties verified:**
- **Property 8**: Context optimization always fits within token budget

**Learn from these tests:**
- How token counting works with tiktoken
- Prioritization rules (recent > relevant > tools > summaries > resources)
- How truncation preserves structure
- When reranker is used vs recency-based ranking

**Example test to understand:**
```python
def test_prioritization_order():
    """Shows how context elements are prioritized"""
    # Demonstrates recent message preservation
    # Shows relevance ranking
    # Illustrates truncation strategy
```

#### 6. Streaming Response Tests

**What it tests:** Real-time response streaming with SSE

**Unit Tests:**
```bash
pytest context_engine/tests/test_streaming_handler_unit.py -v
```

**Key test scenarios:**
- Chunk generation and yielding
- Full response collection for persistence
- Client disconnect handling
- Error recovery with partial responses
- Empty chunk filtering

**Property-Based Tests:**
```bash
pytest context_engine/tests/test_streaming_handler_properties.py -v
```

**Properties verified:**
- **Property 7**: Streaming maintains completeness (concatenated chunks = full response)

**Learn from these tests:**
- How async generators work for streaming
- SSE protocol implementation
- Client disconnect detection
- Partial response preservation on errors

**Example test to understand:**
```python
async def test_streaming_completeness():
    """Verifies streamed chunks equal full response"""
    # Shows chunk collection
    # Demonstrates concatenation
    # Proves no data loss
```

#### 7. Adaptive Memory Strategy Tests

**What it tests:** Dynamic store selection based on conversation characteristics

**Unit Tests:**
```bash
pytest context_engine/tests/test_adaptive_memory_strategy_unit.py -v
```

**Key test scenarios:**
- Store selection based on turn count
- Migration from in-memory to Redis at threshold
- Archiving logic for inactive conversations
- Store tracking and retrieval

**Property-Based Tests:**
```bash
pytest context_engine/tests/test_adaptive_memory_strategy_properties.py -v
```

**Properties verified:**
- **Property 11**: Adaptive strategy selects correct store based on turn count

**Learn from these tests:**
- When in-memory vs Redis is selected
- How migration is triggered and executed
- Turn count tracking
- Conversation age calculation

**Example test to understand:**
```python
def test_migration_trigger():
    """Shows when and how migration occurs"""
    # Demonstrates threshold crossing
    # Shows data transfer between stores
    # Illustrates cleanup of source store
```

#### 8. Performance Metrics Tests

**What it tests:** Metrics collection, aggregation, and percentile calculations

**Unit Tests:**
```bash
pytest context_engine/tests/test_performance_metrics_unit.py -v
```

**Key test scenarios:**
- Request timing recording
- Cache statistics tracking
- Token usage monitoring
- Percentile calculations (p95, p99)
- Time window filtering
- Metrics cleanup

**Learn from these tests:**
- How metrics are stored in Redis with time bucketing
- Percentile calculation using numpy
- Aggregation across time windows
- Cleanup of old metrics

**Example test to understand:**
```python
def test_percentile_calculations():
    """Shows how p95 and p99 are calculated"""
    # Demonstrates numpy percentile usage
    # Shows distribution analysis
    # Illustrates SLA monitoring
```

#### 9. Graceful Degradation Tests

**What it tests:** System resilience when dependencies fail

**Unit Tests:**
```bash
pytest context_engine/tests/test_graceful_degradation_unit.py -v
```

**Key test scenarios:**
- Redis failure fallback to in-memory
- MongoDB failure continues with session memory only
- Cache read/write errors don't block requests
- LLM failure returns cached response if available
- Health check detection and recovery

**Property-Based Tests:**
```bash
pytest context_engine/tests/test_graceful_degradation_properties.py -v
```

**Properties verified:**
- **Property 12**: Graceful degradation maintains availability despite component failures

**Learn from these tests:**
- Fallback mechanisms for each dependency
- Health check implementation
- Error handling patterns
- Degraded mode operation

**Example test to understand:**
```python
def test_redis_fallback():
    """Shows automatic fallback to in-memory cache"""
    # Demonstrates failure detection
    # Shows fallback activation
    # Illustrates continued operation
```

#### 10. Integration Tests

**End-to-End Tests:**
```bash
pytest context_engine/tests/test_integration_caching_e2e.py -v
pytest context_engine/tests/test_integration_memory_coordination.py -v
pytest context_engine/tests/test_integration_error_handling.py -v
```

**What they test:**
- Complete request flow with all features enabled
- Cache warming on startup
- Concurrent requests with cache contention
- Memory migration scenarios
- Streaming with client disconnect
- Error propagation and recovery

**Learn from these tests:**
- How all components work together
- Real-world usage patterns
- Performance under load
- Error handling in production scenarios

### Testing Dependencies

The project includes several testing-specific dependencies added to `pyproject.toml`:

**pytest-asyncio (>=0.21.0)**
- Enables async/await support in pytest tests
- Required for testing async FastAPI endpoints and async service methods
- Automatically handles event loop management in tests

**hypothesis (>=6.0.0)**
- Property-based testing framework
- Generates hundreds of random test cases automatically
- Finds edge cases developers might miss
- Provides minimal failing examples when properties are violated

**pymongo (>=4.14.0)**
- MongoDB Python driver
- Required for E2E tests to verify data persistence in real MongoDB
- Allows direct database queries to validate side effects
- Used in test fixtures to clean up test data

**redis (>=4.0.0)**
- Redis Python client
- Required for E2E tests to verify session memory in real Redis
- Enables direct cache inspection and manipulation in tests
- Used in test fixtures for data cleanup

**Installation:**
```bash
# All testing dependencies are included in pyproject.toml
uv sync

# Or install individually
uv pip install pytest-asyncio hypothesis pymongo redis
```

### Property-Based Testing with Hypothesis

The project uses [Hypothesis](https://hypothesis.readthedocs.io/) for property-based testing, which generates hundreds of test cases automatically to verify properties hold across a wide range of inputs.

**Benefits:**
- Finds edge cases developers might miss
- Verifies properties hold universally, not just for specific examples
- Generates minimal failing examples when properties are violated
- Provides confidence in correctness across input space

**Example property test:**
```python
@given(
    query=st.text(min_size=10, max_size=200),
    session_id=st.text(min_size=5, max_size=50)
)
def test_semantic_cache_equivalence(query, session_id):
    """Property: Similar queries return equivalent responses"""
    # Hypothesis generates many query/session_id combinations
    # Test verifies property holds for all of them
```

### Running Tests by Feature

```bash
# Caching features
pytest context_engine/tests/test_semantic_cache_*.py -v
pytest context_engine/tests/test_mcp_tool_cache_*.py -v

# Memory features
pytest context_engine/tests/test_intelligent_compressor_*.py -v
pytest context_engine/tests/test_adaptive_memory_strategy_*.py -v

# Performance features
pytest context_engine/tests/test_parallel_loading_*.py -v
pytest context_engine/tests/test_smart_context_manager_*.py -v
pytest context_engine/tests/test_streaming_handler_*.py -v
pytest context_engine/tests/test_performance_metrics_*.py -v

# Resilience features
pytest context_engine/tests/test_graceful_degradation_*.py -v

# Integration tests
pytest context_engine/tests/test_integration_*.py -v
```

### Understanding Features Through Testing

**For New Developers:** The best way to understand how each feature works is to read and run its tests. Each test demonstrates:
- What the feature does
- How to configure it
- Expected inputs and outputs
- Edge cases and error handling
- Integration with other components

**Learning Path:**
1. **Start with unit tests** to understand individual components
2. **Read property tests** to see what guarantees the system provides
3. **Study integration tests** to see how components work together
4. **Run E2E tests** to see complete production-like flows

**Example: Learning About Semantic Caching**
```bash
# 1. Read the unit tests to understand basic behavior
cat context_engine/tests/test_semantic_cache_unit.py

# 2. Run the tests to see them in action
pytest context_engine/tests/test_semantic_cache_unit.py -v -s

# 3. Read property tests to understand guarantees
cat context_engine/tests/test_semantic_cache_properties.py

# 4. Run property tests to see random test generation
pytest context_engine/tests/test_semantic_cache_properties.py -v --hypothesis-show-statistics

# 5. Modify the code and see which tests fail
# This teaches you what each test validates
```

**Example: Learning About Memory Compression**
```bash
# 1. Understand the compression algorithm
cat context_engine/tests/test_intelligent_compressor_unit.py

# 2. See entity extraction in action
pytest context_engine/tests/test_intelligent_compressor_unit.py::test_entity_extraction -v -s

# 3. Understand compression triggers
pytest context_engine/tests/test_intelligent_compressor_unit.py::test_compression_trigger -v -s

# 4. See property guarantees
pytest context_engine/tests/test_intelligent_compressor_properties.py -v
```

**Example: Learning About E2E Flows**
```bash
# 1. Start real services
docker-compose -f docker-compose.test.yml up -d

# 2. Set API key
export OPENAI_API_KEY="your-key"

# 3. Run a simple E2E test with verbose output
pytest context_engine/tests/test_e2e_request_flow.py::test_basic_request -v -s

# 4. Inspect the database to see what was persisted
docker exec -it context_engine_test_mongodb mongosh \
  -u test_user -p test_password \
  --eval "use context_engine_test; db.sessions.find().pretty()"

# 5. Check Redis for session data
docker exec -it context_engine_test_redis valkey-cli KEYS "*"
```

### Test-Driven Development Workflow

When adding new features or making enhancements:

1. **Read existing tests** to understand current behavior
2. **Write failing tests** for new functionality
3. **Implement feature** to make tests pass
4. **Add property tests** to verify correctness across input space
5. **Add E2E tests** to validate with real services
6. **Run full test suite** to ensure no regressions

**Example workflow for adding a new cache type:**
```bash
# 1. Study existing cache tests
cat context_engine/tests/test_semantic_cache_unit.py

# 2. Create new test file
touch context_engine/tests/test_my_cache_unit.py

# 3. Write tests (they will fail initially)
# 4. Implement cache
# 5. Run tests until they pass
pytest context_engine/tests/test_my_cache_unit.py -v

# 6. Add property tests
touch context_engine/tests/test_my_cache_properties.py

# 7. Add E2E tests with real Redis
touch context_engine/tests/test_e2e_my_cache.py

# 8. Run full suite
pytest -v
```

### Developer Onboarding Checklist

**Day 1: Environment Setup**
- [ ] Install Python 3.11+, uv, Docker
- [ ] Clone repository and install dependencies: `uv sync`
- [ ] Set up environment variables: `source set_env.sh`
- [ ] Start Docker services: `docker-compose -f docker-compose.test.yml up -d`
- [ ] Run basic tests: `pytest context_engine/tests/test_config_validation.py -v`

**Day 2: Understanding Architecture**
- [ ] Read [structure.md](.kiro/steering/structure.md) for project organization
- [ ] Read [product.md](.kiro/steering/product.md) for product overview
- [ ] Read [tech.md](.kiro/steering/tech.md) for tech stack details
- [ ] Explore `context_engine/` directory structure
- [ ] Review `context_engine/app.py` for FastAPI setup

**Day 3: Learning Through Tests**
- [ ] Run all unit tests: `pytest context_engine/tests/test_*_unit.py -v`
- [ ] Read semantic cache tests to understand caching
- [ ] Read memory compression tests to understand optimization
- [ ] Run property tests to see random test generation
- [ ] Study integration tests for component interactions

**Day 4: E2E Testing**
- [ ] Read [E2E_TEST_ENVIRONMENT.md](E2E_TEST_ENVIRONMENT.md)
- [ ] Start Docker services and verify health
- [ ] Run E2E request flow tests
- [ ] Inspect MongoDB and Redis to see persisted data
- [ ] Run streaming tests to understand SSE
- [ ] Run error handling tests to see resilience

**Day 5: Making Changes**
- [ ] Pick a small feature or bug fix
- [ ] Write failing tests first
- [ ] Implement the change
- [ ] Run tests until they pass
- [ ] Add property tests if applicable
- [ ] Run full test suite: `pytest -v`
- [ ] Submit pull request with tests

**Ongoing: Feature Deep Dives**
- [ ] Study each feature's tests (see "Feature-Specific Testing Guide" above)
- [ ] Modify code and observe which tests fail (teaches dependencies)
- [ ] Add new test cases for edge cases you discover
- [ ] Improve test coverage for areas you work on

## Configuration

### Main Configuration File

`context_engine/config/context_engine_config.yaml` contains all service configuration:

```yaml
# Performance settings
performance:
  parallel_loading:
    enabled: true
    timeout: 2.0
    prefetch_enabled: true

# Caching configuration
caching:
  semantic_cache:
    enabled: true
    similarity_threshold: 0.92
    ttl_seconds: 3600
    max_entries: 10000
    embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  
  tool_cache:
    enabled: true
    default_ttl: 300
    tool_specific_ttl:
      database_query: 600
      api_call: 180
      file_read: 900
  
  memory_compression:
    enabled: true
    token_threshold: 0.8
    compression_target: 0.6
    keep_recent_messages: 3

# Memory storage
memory:
  session_store:
    type: "redis"  # or "inmemory"
    ttl_seconds: 3600
  
  summary_store:
    type: "mongodb"
    enabled: true
  
  adaptive_strategy:
    enabled: true
    turn_threshold: 5  # Switch to Redis after 5 turns
    archive_after_minutes: 30  # Archive inactive conversations

# LLM configuration
llm:
  provider: "openai"  # or "bedrock"
  model: "gpt-4"
  temperature: 0.7
  max_tokens: 2000
  streaming:
    enabled: true
    chunk_size: 50  # Target characters per chunk

# MCP client configuration
mcp:
  tool_selection:
    enabled: true
    max_tools: 5
  
  execution:
    timeout: 30
    retry_attempts: 2

# Performance metrics configuration
metrics:
  enabled: true
  retention_hours: 24  # How long to keep metrics data
  redis_prefix: "metrics"  # Redis key prefix for metrics storage
```

### Adaptive Memory Strategy Configuration

The adaptive memory strategy optimizes storage selection based on conversation characteristics:

**Parameters:**
- `enabled`: Enable/disable adaptive strategy (default: false)
- `turn_threshold`: Number of turns before migrating to Redis (default: 5)
- `archive_after_minutes`: Minutes of inactivity before archiving (default: 30)

**Example Configuration:**
```yaml
memory:
  adaptive_strategy:
    enabled: true
    turn_threshold: 5
    archive_after_minutes: 30
```

**Behavior:**
- **Turn Count < Threshold**: Uses in-memory store for fast access
- **Turn Count ≥ Threshold**: Uses Redis store for persistence
- **Migration**: Automatically migrates session data when threshold is crossed
- **Archiving**: Marks inactive conversations for cleanup (future feature)

**Integration with MemoryCoordinator:**

The `MemoryCoordinator` automatically uses the adaptive strategy when configured:

```python
from context_engine.memory.memory_coordinator import MemoryCoordinator
from context_engine.memory.adaptive_memory_strategy import AdaptiveMemoryStrategy
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore

# Create stores
redis_store = RedisSessionMemoryStore(redis_client=redis_client, ttl_seconds=86400)
inmemory_store = InMemorySessionMemoryStore(ttl_seconds=3600)

# Create adaptive strategy
adaptive_strategy = AdaptiveMemoryStrategy(
    redis_store=redis_store,
    inmemory_store=inmemory_store,
    turn_threshold=5,
    archive_after_minutes=30
)

# Create coordinator with adaptive strategy
coordinator = MemoryCoordinator(
    store=inmemory_store,  # Default store
    language_model=llm,
    adaptive_strategy=adaptive_strategy
)

# The coordinator will automatically select and migrate stores
memory, context = coordinator.build(business_id="acme", session_id="session-123")
```

**Monitoring:**

The adaptive strategy logs all store selections and migrations:

```
INFO: Session session-123: turn_count=3 < 5, selecting in-memory store
INFO: Session session-123: turn_count=5 >= 5, selecting Redis store
INFO: Session session-123: Migrating from InMemorySessionMemoryStore to RedisSessionMemoryStore (turn_count=5)
INFO: Session session-123: successfully migrated from InMemorySessionMemoryStore to RedisSessionMemoryStore
```

### Environment Variables

Override configuration with environment variables:

```bash
# LLM Configuration
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4"

# Database Configuration
export MONGODB_URI="mongodb://localhost:27017"
export REDIS_HOST="localhost"
export REDIS_PORT="6379"

# AWS Configuration
export AWS_REGION="us-east-1"
export AWS_ACCESS_KEY_ID="..."
export AWS_SECRET_ACCESS_KEY="..."

# Observability
export LANGFUSE_PUBLIC_KEY="pk-..."
export LANGFUSE_SECRET_KEY="sk-..."
export LANGFUSE_HOST="https://cloud.langfuse.com"

# Feature Flags
export ENABLE_PARALLEL_LOADING="true"
export ENABLE_SEMANTIC_CACHE="true"
export ENABLE_TOOL_CACHE="true"
```

## Development

### Project Structure

See [structure.md](.kiro/steering/structure.md) for detailed project organization.

Key directories:
- `context_engine/service/` - Business logic and orchestration
- `context_engine/client/mcp/` - MCP client implementation
- `context_engine/memory/` - Memory management and compression
- `context_engine/cache/` - Caching implementations
- `context_engine/fusion/` - Context fusion and parallel loading
- `context_engine/tests/` - Test suite

### Adding New Features

1. **New MCP Tool**: Add tool configuration to `context_engine_config.yaml`
2. **New Cache Type**: Implement `BaseCache` interface in `context_engine/cache/`
3. **New Memory Store**: Implement `SessionMemoryStore` interface
4. **New LLM Provider**: Add provider configuration in `llm` section

### Dependency Injection

The project uses `dependency-injector` for IoC:

```python
from context_engine.di.context_engine_container import ContextEngineContainer

# Initialize container
container = ContextEngineContainer()
container.config.from_yaml('context_engine/config/context_engine_config.yaml')

# Get service
service = container.context_engine_service()
```

## Performance Optimization

### Smart Context Window Management

The service includes intelligent context optimization to fit within token budgets while maximizing relevance:

**Features:**
- **Token Budget Enforcement**: Never exceeds configured token limits
- **Relevance Ranking**: Prioritizes most relevant content using reranker or recency
- **Recent Message Preservation**: Always includes the most recent N messages
- **Tool Result Truncation**: Intelligently truncates large tool outputs
- **Summary Inclusion**: Includes summaries when space permits

**Configuration:**
```yaml
context_optimization:
  enabled: true
  max_tokens: 4000
  recent_message_count: 3
  reranker_enabled: false  # Optional semantic reranking
```

**How it works:**
1. Recent messages are always preserved (default: last 3)
2. Older messages are ranked by relevance to current query
3. Tool results are included and truncated if needed
4. Summaries fill remaining space
5. Resources are added if budget allows

### Parallel Context Loading

When enabled, the service loads session memory, business summaries, and prefetched data concurrently:

**Benefits:**
- Reduces latency by up to 50% for requests requiring multiple data sources
- Non-blocking prefetch for predictive context loading
- Graceful degradation on partial failures

**Configuration:**
```yaml
performance:
  parallel_loading:
    enabled: true
    timeout: 2.0  # Max wait time per operation
```

### Semantic Caching

Embedding-based cache for similar queries:

**Benefits:**
- Avoids redundant LLM calls for semantically similar queries
- Configurable similarity threshold (default: 0.92)
- Automatic TTL and LRU eviction

**Hit Rate:** Typically 30-50% for conversational workloads

### Adaptive Memory Strategy

Dynamically selects optimal storage backend based on conversation characteristics:

**Benefits:**
- Short conversations use fast in-memory storage
- Long conversations automatically migrate to Redis for persistence
- Reduces Redis load for ephemeral conversations
- Survives service restarts for active conversations

**How it works:**
1. Conversations start in in-memory storage for speed
2. When turn count reaches threshold (default: 5), automatically migrates to Redis
3. Inactive conversations can be archived based on age
4. Migration is transparent to the application

**Configuration:**
```yaml
memory:
  adaptive_strategy:
    enabled: true
    turn_threshold: 5  # Migrate to Redis after 5 turns
    archive_after_minutes: 30  # Archive after 30 minutes of inactivity
```

**Use Cases:**
- High-volume applications with many short conversations
- Cost optimization by reducing Redis storage for ephemeral sessions
- Automatic persistence for long-running conversations
- Resource efficiency in multi-tenant environments

### Memory Compression

Intelligent compression reduces token usage while preserving context:

**Benefits:**
- 40%+ token reduction
- Preserves key entities and facts
- Maintains recent messages in full
- Triggered automatically when token budget is exceeded

**How it works:**
1. Monitors token count in conversation history
2. When 80% of token budget is reached, triggers compression
3. Extracts entities from older messages (names, dates, facts)
4. Compresses older messages into summary while preserving entities
5. Keeps most recent N messages (default: 3) in full
6. Updates rolling summary with compressed content

**Configuration:**
```yaml
memory_compression:
  enabled: true
  token_threshold: 0.8  # Trigger at 80% of budget
  compression_target: 0.6  # Target 60% of original size
  keep_recent_messages: 3  # Always preserve last 3 messages
```

### Streaming Responses

Real-time response streaming using Server-Sent Events (SSE):

**Benefits:**
- Improved perceived latency - users see responses immediately
- Better user experience for long responses
- Graceful handling of client disconnects
- Full response collection for memory persistence

**How it works:**
1. Client connects to `/v1/context-engine/stream` endpoint
2. Context loading and tool execution happen normally
3. LLM response is streamed chunk-by-chunk as generated
4. Each chunk is sent as SSE event: `data: <chunk>\n\n`
5. Stream ends with `data: [DONE]\n\n`
6. Full response is collected internally for memory persistence

**Error Handling:**
- Client disconnect: Stream is canceled, partial response logged
- LLM error: Error event sent, stream closed gracefully
- Network error: Client receives error event and can retry

**Configuration:**
```yaml
llm:
  streaming:
    enabled: true
    chunk_size: 50  # Target characters per chunk
```

**Use Cases:**
- Interactive chat interfaces requiring real-time feedback
- Long-form content generation (reports, summaries)
- Applications where perceived latency matters
- Mobile apps with variable network conditions

### Performance Metrics Collection

The service includes comprehensive performance metrics collection for monitoring and optimization:

**Tracked Metrics:**
- **Request Volume**: Total requests processed in time window
- **Cache Performance**: Hit rates for semantic and tool caches
- **Response Times**: Average, p95, and p99 latency measurements
- **Stage Timings**: Breakdown of time spent in each processing stage:
  - Cache check time
  - Memory load time
  - Tool execution time
  - Context optimization time
  - LLM invocation time
  - Persistence time
- **Token Usage**: Total tokens consumed and savings from compression
- **Compression Ratio**: Average compression achieved across requests

**Storage:**
- Metrics are stored in Redis with time-based bucketing (hourly)
- Automatic cleanup of old metrics based on retention policy
- Efficient aggregation using sorted sets and hash maps

**Configuration:**
```yaml
metrics:
  enabled: true
  retention_hours: 24  # Keep metrics for 24 hours
  redis_prefix: "metrics"
```

**Accessing Metrics:**
```bash
# Get metrics for last hour (default)
curl http://localhost:8000/v1/metrics

# Get metrics for last 6 hours
curl http://localhost:8000/v1/metrics?hours=6

# Get metrics for last 24 hours (max)
curl http://localhost:8000/v1/metrics?hours=24
```

**Integration with Monitoring Tools:**

The metrics endpoint can be integrated with monitoring and alerting systems:

```python
# Example: Prometheus exporter
import requests
from prometheus_client import Gauge

# Define metrics
cache_hit_rate = Gauge('context_engine_cache_hit_rate', 'Cache hit rate')
p95_latency = Gauge('context_engine_p95_latency_seconds', 'P95 response time')
token_savings = Gauge('context_engine_token_savings_total', 'Total tokens saved')

# Fetch and export metrics
def collect_metrics():
    response = requests.get('http://localhost:8000/v1/metrics?hours=1')
    data = response.json()
    
    if data['success']:
        metrics = data['metrics']
        cache_hit_rate.set(metrics['cache_hit_rate'])
        p95_latency.set(metrics['p95_response_time'])
        token_savings.set(metrics['token_savings'])
```

**Use Cases:**
- **Performance Monitoring**: Track response times and identify degradation
- **Capacity Planning**: Analyze request volume trends and resource usage
- **Cost Optimization**: Monitor token usage and compression effectiveness
- **SLA Compliance**: Verify p95/p99 latencies meet service level agreements
- **Cache Tuning**: Optimize cache hit rates by adjusting similarity thresholds
- **Bottleneck Identification**: Use stage timings to find performance bottlenecks

## Troubleshooting

### Common Issues

**1. Redis Connection Failed**
- Check Redis is running: `redis-cli ping`
- Verify connection settings in config
- Service will fall back to in-memory storage

**2. MongoDB Connection Failed**
- Check MongoDB is running: `mongosh`
- Verify URI in configuration
- Long-term summaries will be disabled

**3. MCP Server Not Found**
- Verify MCP server is installed and accessible
- Check server configuration in YAML
- Review logs for connection errors

**4. High Latency**
- Enable parallel loading in configuration
- Enable semantic and tool caching
- Check Redis/MongoDB connection latency
- Review LLM response times in Langfuse

**5. Memory Compression Not Working**
- Verify `tiktoken` is installed
- Check token threshold configuration
- Review compression logs for errors

### Debug Mode

Enable debug mode in requests for detailed logging:

```json
{
  "query": "test query",
  "debug": true
}
```

Response includes debug logs:
```json
{
  "response": "...",
  "debug_logs": [
    "Tool selection: selected 2 tools",
    "Tool execution: database_query completed in 150ms",
    "Cache hit: semantic cache (similarity: 0.94)"
  ]
}
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Run the test suite: `pytest`
5. Submit a pull request

## License

[Add license information]

## Support

For issues and questions:
- GitHub Issues: [repository-url]/issues
- Documentation: [docs-url]
- Email: [support-email]
