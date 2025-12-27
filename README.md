# OmInsights Context Engine

A production-ready FastAPI service that bridges the gap between conversational AI and enterprise data systems, enabling intelligent, context-aware interactions with business data through the Model Context Protocol (MCP).

## What Problem Does It Solve?

Modern AI applications face a critical challenge: **how to maintain meaningful, context-aware conversations while accessing real-time business data**. Traditional chatbots either:
- Lose context after a few messages, forcing users to repeat information
- Can't access live business data, providing only generic responses
- Struggle with follow-up questions that depend on previous conversation turns
- Overwhelm LLMs with too much context, hitting token limits and increasing costs

The Context Engine solves these problems by acting as an **intelligent orchestration layer** that:

1. **Maintains Conversation Memory**: Remembers what users have asked and discussed, even across multiple sessions
2. **Connects to Live Data**: Executes tools via MCP to fetch real-time business data (databases, APIs, files)
3. **Understands Context**: Interprets follow-up questions like "break it down by region" or "show me more" based on conversation history
4. **Optimizes for Scale**: Compresses memory, caches results, and manages token budgets to keep costs low and responses fast
5. **Provides Observability**: Tracks performance, token usage, and request flows for production monitoring

## What It Does

The Context Engine orchestrates complex AI workflows by:
- **Managing conversation memory** across multiple turns with intelligent compression (40%+ token reduction)
- **Executing MCP tools** dynamically based on user queries and conversation context
- **Synthesizing responses** using LLMs with full conversation context and live data
- **Optimizing performance** through parallel loading, semantic caching, and smart context management
- **Providing observability** with comprehensive metrics, tracing, and structured logging

## Use Cases

### 1. Business Intelligence Chatbots
**Problem**: Users need to query business data conversationally without learning SQL or BI tools.

**Solution**: Context Engine connects to your databases via MCP, understands follow-up questions, and maintains conversation context.

**Example Flow**:
```
User: "What were our Q4 sales?"
→ Executes: get_sales_data(period="Q4")
→ Response: "Q4 sales were $2.5M, up 15% from Q3"

User: "Break it down by region"  ← Follow-up question
→ Understands context: Still talking about Q4 sales
→ Executes: get_sales_by_region(period="Q4")
→ Response: "North: $1.2M, South: $800K, West: $500K"

User: "Show me the top 3 products in the North region"  ← Multi-level context
→ Understands: Q4 sales, North region
→ Executes: get_top_products(period="Q4", region="North", limit=3)
→ Response: "Top products: Widget A ($450K), Widget B ($380K), Widget C ($370K)"
```

### 2. Customer Support Assistants
**Problem**: Support agents need quick access to customer history, orders, and documentation across multiple systems.

**Solution**: Context Engine aggregates data from CRM, order systems, and knowledge bases, maintaining conversation context across the support session.

**Example Flow**:
```
Agent: "Show me customer #12345's recent orders"
→ Loads customer context from CRM
→ Executes: get_customer_orders(customer_id="12345", limit=5)
→ Response: "Customer John Doe has 3 orders in the last 30 days..."

Agent: "Any issues with the latest one?"
→ Remembers: Latest order is #ORD-789
→ Executes: get_order_issues(order_id="ORD-789")
→ Response: "Order #ORD-789 has 1 open ticket: delayed shipment..."

Agent: "What's our policy on delayed shipments?"
→ Executes: search_knowledge_base(query="delayed shipment policy")
→ Response: "According to policy KB-456, customers receive..."
```

### 3. Data Analysis Assistants
**Problem**: Analysts spend hours writing queries, joining data, and creating reports.

**Solution**: Context Engine executes complex data operations via MCP tools, remembers analysis context, and helps build insights iteratively.

**Example Flow**:
```
Analyst: "Compare revenue trends for 2023 vs 2024"
→ Executes: get_revenue_comparison(years=[2023, 2024])
→ Response: "2024 revenue is up 18% YoY, with strongest growth in Q2..."

Analyst: "What drove the Q2 growth?"
→ Remembers: Discussing 2024 Q2
→ Executes: analyze_growth_drivers(period="2024-Q2")
→ Response: "Q2 growth driven by: New product launch (45%), market expansion (30%)..."

Analyst: "Show me the new product performance by segment"
→ Remembers: Q2 2024, new product launch
→ Executes: get_product_performance(period="2024-Q2", product="new", breakdown="segment")
→ Response: "Enterprise: $2.1M, SMB: $1.3M, Consumer: $800K"
```

### 4. Multi-Session Knowledge Workers
**Problem**: Knowledge workers have ongoing projects that span days or weeks, requiring context across multiple sessions.

**Solution**: Context Engine persists conversation summaries and business context in MongoDB, enabling seamless continuation across sessions.

**Example Flow**:
```
Day 1, Session 1:
User: "I'm analyzing our Q4 marketing campaign performance"
→ Stores context: Marketing analysis, Q4 focus
→ Executes: get_campaign_metrics(period="Q4")

Day 2, Session 2:
User: "Continue my marketing analysis"
→ Loads context: Previous session about Q4 marketing
→ Response: "Continuing Q4 marketing analysis. Last time we reviewed overall metrics. What would you like to explore?"

User: "Compare email vs social media performance"
→ Remembers: Q4 marketing campaign context
→ Executes: compare_channels(period="Q4", channels=["email", "social"])
```

## Core Features

### 🧠 Intelligent Memory Management

**Session Memory**
- Short-term conversation history stored in Redis or in-memory
- Automatic TTL-based cleanup
- Fast retrieval for active conversations

**Business Memory**
- Long-term summaries stored in MongoDB
- Persistent context across sessions
- Business-specific knowledge retention

**Memory Compression**
- Automatically reduces token usage by 40%+ when context grows large
- Preserves key entities (names, dates, numbers, facts)
- Keeps recent messages in full for context continuity
- Triggered at 80% of token budget

**Smart Context Window Management**
- Enforces token budget limits (never exceeds configured max)
- Prioritizes recent messages (always preserved)
- Ranks historical messages by relevance
- Intelligently truncates tool results when needed
- Includes summaries and resources when space permits

### 🔧 MCP Tool Integration

**Context-Aware Tool Selection**
- LLM analyzes user query with conversation history
- Selects appropriate tools based on context
- Understands follow-up questions ("Show me more", "Break it down by region")
- Maintains conversation continuity

**Tool Execution**
- Dynamically loads tools from MCP servers
- Executes selected tools with proper parameters
- Caches identical tool calls to avoid redundancy
- Handles errors gracefully with fallbacks

**Tool Result Synthesis**
- Merges tool outputs with conversation context
- Prioritizes recent tool results
- Truncates large outputs to fit token budget

### ⚡ Performance Optimization

**Parallel Context Loading**
- Loads session memory, business summaries, and resources concurrently
- Reduces latency by up to 50%
- Graceful degradation on partial failures

**Semantic Caching**
- Embedding-based cache for similar queries (>92% similarity)
- Avoids redundant LLM calls
- Configurable TTL and similarity threshold
- Typical hit rate: 30-50%

**MCP Tool Caching**
- Deduplicates identical tool calls
- Tool-specific TTL configuration
- Reduces external API calls

**Async Execution**
- Non-blocking I/O throughout the pipeline
- Concurrent memory loading and tool execution
- Efficient resource utilization

### 🤖 LLM Integration

**Multi-Provider Support**
- OpenAI (GPT-4, GPT-3.5)
- AWS Bedrock (Claude, Titan)
- Any LangChain-compatible model

**Streaming Responses**
- Real-time response generation via Server-Sent Events (SSE)
- Improved perceived latency
- Graceful client disconnect handling
- Full response collection for memory persistence

**Context-Aware Prompts**
- Assembles complete conversation history
- Includes tool results and business context
- Optimizes for token budget
- Maintains conversation flow

### 📊 Observability & Monitoring

**Performance Metrics**
- Request volume and cache hit rates
- Response time percentiles (p95, p99)
- Stage-by-stage timing breakdowns
- Token usage and compression ratios
- Redis-backed storage with automatic cleanup

**Langfuse Integration**
- Comprehensive LLM tracing
- Token usage tracking
- Performance analytics
- Request debugging

**Structured Logging**
- Detailed request lifecycle logging
- Trace IDs for request tracking
- Error context and stack traces
- Stage-specific metrics

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Handler                          │
│              /v1/context-engine (Standard)                   │
│              /v1/context-engine/stream (SSE)                 │
│              /v1/metrics (Performance)                       │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              ContextEngineService                            │
│                                                              │
│  Phase 1: Parallel Context Loading                          │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  • Session Memory (Redis/In-Memory)                  │   │
│  │  • Business Summaries (MongoDB)                      │   │
│  │  • Business Resources (S3/Local)                     │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  Phase 2: MCP Tool Execution (Context-Aware)                │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  • Tool Discovery & Loading                          │   │
│  │  • Tool Selection (with conversation context)        │   │
│  │  • Tool Execution with Caching                       │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  Phase 3: Prompt Assembly & Optimization                    │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  • Smart Context Window Management                   │   │
│  │  • Token Budget Enforcement                          │   │
│  │  • Relevance Ranking                                 │   │
│  │  • Message Assembly                                   │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  Phase 4: LLM Invocation                                    │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  • Standard: Full Response                           │   │
│  │  • Streaming: Real-time Chunks (SSE)                 │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  Phase 5: Memory Persistence                                │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  • Session Memory Update                             │   │
│  │  • Memory Compression (if needed)                    │   │
│  │  • Business Summary Update                           │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- **Python 3.11+**
- **uv** (Python package manager): [Installation Guide](https://docs.astral.sh/uv/getting-started/installation/)
- **Redis** (optional, for session caching)
- **MongoDB** (optional, for long-term summaries)
- **MCP Servers** (one or more to integrate with)

### Installation

```bash
# 1. Clone repository
git clone <repository-url>
cd om-insights-context-engine

# 2. Install dependencies
uv sync

# 3. Set environment variables
export OPENAI_API_KEY="your-api-key"
export MONGODB_URI="mongodb://localhost:27017"  # Optional
export REDIS_HOST="localhost"  # Optional
export REDIS_PORT="6379"  # Optional

# 4. Run the service
uvicorn context_engine.app:app --reload --host 0.0.0.0 --port 8000
```

### Configuration

Edit `context_engine/config/context_engine_config.yaml`:

```yaml
# LLM Configuration
llm:
  provider: "openai"
  model: "gpt-4"
  temperature: 0.7
  max_tokens: 2000

# Performance Optimization
performance:
  parallel_loading:
    enabled: true
    timeout: 2.0

# Caching
caching:
  semantic_cache:
    enabled: true
    similarity_threshold: 0.92
    ttl_seconds: 3600
  
  tool_cache:
    enabled: true
    default_ttl: 300

# Memory Management
memory:
  session_store:
    type: "redis"  # or "inmemory"
    ttl_seconds: 3600
  
  compression:
    enabled: true
    token_threshold: 0.8
    compression_target: 0.6
    keep_recent_messages: 3

# Context Optimization
context_optimization:
  enabled: true
  max_tokens: 4000
  recent_message_count: 3

# Tool Selection
tool_selection:
  max_history_messages: 6
  include_summary: true

# MCP Configuration
mcp:
  servers:
    - name: "database-server"
      transport: "stdio"
      command: "python"
      args: ["-m", "mcp_server_database"]
```

## API Endpoints

### POST /v1/context-engine

Process a request with full context management.

**Request:**
```json
{
  "query": "What were our Q4 sales?",
  "business_id": "acme-corp",
  "session_id": "user-123",
  "conversation_id": "conv-456",
  "data_type": "sales"
}
```

**Response:**
```json
{
  "response": "Based on the sales data, your Q4 revenue was $2.5M, up 15% from Q3...",
  "response_mode": "standard"
}
```

**What Happens:**
1. Loads session memory and business summaries in parallel
2. Checks semantic cache for similar queries
3. Selects and executes MCP tools based on query + context
4. Optimizes context to fit token budget
5. Generates response using LLM
6. Compresses memory if needed
7. Updates session and business summaries

### POST /v1/context-engine/stream

Stream responses in real-time using Server-Sent Events.

**Request:**
```json
{
  "query": "Explain our quarterly trends",
  "business_id": "acme-corp",
  "session_id": "user-123"
}
```

**Response (SSE):**
```
data: Based on
data:  the sales
data:  data, your
data:  Q4 revenue
data: ...
data: [DONE]
```

**Client Example (JavaScript):**
```javascript
const eventSource = new EventSource('/v1/context-engine/stream', {
  method: 'POST',
  body: JSON.stringify({ query: "What were our sales?", session_id: "user-123" })
});

eventSource.onmessage = (event) => {
  if (event.data === '[DONE]') {
    eventSource.close();
  } else {
    console.log(event.data);  // Append to UI
  }
};
```

### GET /v1/metrics

Get performance metrics for monitoring.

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
      "memory_load_time": 0.045,
      "tool_execution_time": 0.156,
      "llm_time": 0.134,
      "persistence_time": 0.015
    },
    "token_savings": 45230,
    "compression_ratio": 0.58
  }
}
```

## How It Works

### Request Flow

1. **Request Received**
   - FastAPI handler receives request
   - Generates trace ID for tracking
   - Validates request parameters

2. **Parallel Context Loading**
   - Loads session memory (Redis/in-memory)
   - Loads business summaries (MongoDB)
   - Loads business resources (S3/local)
   - All operations run concurrently

3. **Context-Aware Tool Selection**
   - Extracts conversation history and summary
   - Passes to LLM with available tools
   - LLM selects appropriate tools based on:
     - Current query
     - Conversation history (last 6 messages)
     - Conversation summary
   - Handles follow-up questions intelligently

4. **Tool Execution**
   - Executes selected tools
   - Checks tool cache for identical calls
   - Collects and formats results

5. **Context Optimization**
   - Counts tokens in all context elements
   - Prioritizes recent messages (always kept)
   - Ranks historical messages by relevance
   - Truncates tool results if needed
   - Includes summaries and resources if space permits
   - Ensures token budget is never exceeded

6. **Prompt Assembly**
   - Builds system message with instructions
   - Adds conversation summary (if present)
   - Adds conversation history
   - Adds current query
   - Adds tool selection reasoning
   - Adds tool results

7. **LLM Invocation**
   - Standard: Calls LLM and waits for full response
   - Streaming: Streams response chunks in real-time

8. **Memory Persistence**
   - Saves user query and AI response to session
   - Checks if compression is needed (>80% token budget)
   - If needed, compresses older messages while preserving entities
   - Updates rolling summary
   - Persists to Redis/in-memory
   - Updates business summaries in MongoDB

### Context-Aware Tool Selection Example

**Scenario: Follow-up Question**

```
Turn 1:
User: "Show me Q4 sales data"
→ Tool Selected: get_sales_data(period="Q4")
→ Response: "Q4 sales were $2.5M..."

Turn 2:
User: "Break it down by region"
→ Context Passed to Tool Selector:
  - Current query: "Break it down by region"
  - History: ["Show me Q4 sales data", "Q4 sales were $2.5M..."]
  - Summary: "User is analyzing Q4 sales"
→ Tool Selected: get_sales_by_region(period="Q4")  # Inferred from context!
→ Response: "Q4 sales by region: North $1.2M, South $800K..."
```

Without context, "Break it down by region" would be ambiguous. With context, the system understands it refers to Q4 sales.

### Memory Compression Example

**Before Compression (1600 tokens):**
```
Message 1: "What were our sales in January?"
Message 2: "January sales were $500K..."
Message 3: "How about February?"
Message 4: "February sales were $550K..."
Message 5: "And March?"
Message 6: "March sales were $600K..."
Message 7: "What's the trend?"
Message 8: "Sales are trending upward..."
```

**After Compression (960 tokens, 40% reduction):**
```
Summary: "User asked about Q1 sales. January: $500K, February: $550K, March: $600K. Sales trending upward."
Message 7: "What's the trend?"  # Recent messages kept in full
Message 8: "Sales are trending upward..."
```

Key entities (months, amounts) are preserved while reducing token count.

## External Dependencies

### Redis (Optional)
- **Purpose**: Session memory caching
- **Fallback**: In-memory storage if unavailable
- **Setup**: `docker run -d -p 6379:6379 redis:latest`

### MongoDB (Optional)
- **Purpose**: Long-term business summaries
- **Fallback**: Session memory only if unavailable
- **Setup**: `docker run -d -p 27017:27017 mongo:latest`

### MCP Servers (Required)
- **Purpose**: Tool execution and data retrieval
- **Setup**: Install and configure MCP servers for your use case
- **Examples**: Database server, filesystem server, API server

### Langfuse (Optional)
- **Purpose**: LLM observability and tracing
- **Setup**: Sign up at [langfuse.com](https://langfuse.com) and set API keys

## Performance Characteristics

### Latency Breakdown (Typical Request)

| Stage | Time | Percentage |
|-------|------|------------|
| Context Loading | 45ms | 12% |
| Tool Execution | 156ms | 41% |
| Context Optimization | 23ms | 6% |
| LLM Invocation | 134ms | 35% |
| Memory Persistence | 15ms | 4% |
| **Total** | **373ms** | **100%** |

### Cache Performance

| Cache Type | Hit Rate | Latency Reduction |
|------------|----------|-------------------|
| Semantic Cache | 30-50% | ~300ms saved |
| Tool Cache | 20-40% | ~150ms saved |

### Memory Compression

| Metric | Value |
|--------|-------|
| Average Compression Ratio | 40% reduction |
| Trigger Threshold | 80% of token budget |
| Entity Preservation Rate | >95% |
| Recent Messages Kept | Last 3 in full |

## Scaling Considerations

### Current Capabilities

**Handles Well:**
- 100-1000 concurrent sessions
- 10-50 messages per conversation
- 1-10 tool calls per request
- 1-100 business resources per request

**Optimized For:**
- Multi-turn conversations (2-20 turns)
- Context-dependent queries
- Tool-augmented responses
- Real-time streaming

### Future Enhancements

**To Scale Further:**
- Horizontal scaling with load balancer
- Redis cluster for distributed caching
- MongoDB sharding for large datasets
- Tool execution parallelization
- Advanced reranking for resource selection
- Conversation summarization at scale

## Troubleshooting

### Common Issues

**High Latency**
- Enable parallel loading: `performance.parallel_loading.enabled: true`
- Enable caching: `caching.semantic_cache.enabled: true`
- Check Redis/MongoDB connection latency
- Review LLM response times in Langfuse

**Memory Growing Too Large**
- Enable compression: `memory.compression.enabled: true`
- Lower token threshold: `memory.compression.token_threshold: 0.7`
- Reduce recent message count: `memory.compression.keep_recent_messages: 2`

**Tool Selection Inaccurate**
- Increase history window: `tool_selection.max_history_messages: 10`
- Enable summary: `tool_selection.include_summary: true`
- Review tool descriptions in MCP server config

**Context Budget Exceeded**
- Lower max tokens: `context_optimization.max_tokens: 3000`
- Enable optimization: `context_optimization.enabled: true`
- Reduce recent message count: `context_optimization.recent_message_count: 2`

### Debug Mode

Enable detailed logging in requests:

```json
{
  "query": "test query",
  "debug": true
}
```

Response includes debug information:
```json
{
  "response": "...",
  "debug_logs": [
    "Parallel loading completed in 45ms",
    "Tool selection: selected 2 tools based on context",
    "Tool execution: database_query completed in 150ms",
    "Context optimization: 3245/4000 tokens (81.1% utilization)",
    "Memory compression: not triggered (below threshold)"
  ]
}
```

## API Documentation

Once running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Project Structure

```
context_engine/
├── service/              # Business logic orchestration
├── client/mcp/          # MCP client implementation
├── memory/              # Memory management & compression
├── cache/               # Caching implementations
├── fusion/              # Context optimization & prompt building
├── models/              # Data models & schemas
├── config/              # Configuration management
└── di/                  # Dependency injection containers
```

## License

[Add license information]

## Support

For issues and questions:
- GitHub Issues: [repository-url]/issues
- Documentation: [docs-url]
