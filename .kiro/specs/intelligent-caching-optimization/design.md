# Design Document: Intelligent Caching & Performance Optimization

## Overview

This design enhances the Context Engine with multi-layer intelligent caching, memory optimization, and performance improvements to achieve sub-100ms response times for cached queries while maintaining intelligent context management. The system will implement semantic caching, predictive prefetching, streaming responses, and adaptive memory strategies to create a high-performance chatbot experience.

### Key Performance Targets

- **Cached queries**: <100ms response time
- **Uncached queries**: <2s response time (50% improvement)
- **Cache hit rate**: >60% for typical workloads
- **Memory compression**: 40%+ token reduction while maintaining context quality
- **LLM cost reduction**: 30-50% through caching and compression

## Architecture

### Current Architecture (Baseline)

```
Request → Handler → ContextEngineService
                    ↓
                    MemoryCoordinator (load session + summaries)
                    ↓
                    MCPClient (execute tools)
                    ↓
                    PromptBuilder (assemble context)
                    ↓
                    LLM (generate response)
                    ↓
                    MemoryCoordinator (persist)
```

### Enhanced Architecture with Caching Layers

```
Request → Handler → CacheInterceptor (semantic cache check)
                    ↓ (cache miss)
                    ContextEngineService
                    ↓
                    ParallelLoader (session + summaries + prefetch)
                    ↓
                    MCPClient (with result caching)
                    ↓
                    SmartContextManager (intelligent pruning)
                    ↓
                    PromptBuilder (optimized assembly)
                    ↓
                    LLM (streaming generation)
                    ↓
                    CacheWriter (store in semantic cache)
                    ↓
                    MemoryCoordinator (async persist)
```

## Components and Interfaces

### 1. Semantic Cache Layer

**Purpose**: Cache responses based on semantic similarity rather than exact query matching.

**Components**:

```python
class SemanticCache:
    """
    Semantic cache using embedding-based similarity matching.
    Stores query embeddings and responses with TTL and LRU eviction.
    """
    
    def __init__(
        self,
        embedding_model: BaseEmbeddings,
        redis_client: Redis,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 3600,
        max_entries: int = 10000
    ):
        pass
    
    async def get(self, query: str, session_id: str) -> Optional[CachedResponse]:
        """
        Check cache for semantically similar query.
        Returns cached response if similarity > threshold.
        """
        pass
    
    async def set(
        self,
        query: str,
        response: str,
        session_id: str,
        metadata: Dict[str, Any]
    ) -> None:
        """Store query embedding and response in cache."""
        pass
    
    async def invalidate(self, session_id: str) -> None:
        """Invalidate all cache entries for a session."""
        pass


class CachedResponse(BaseModel):
    """Cached response with metadata."""
    response: str
    timestamp: datetime
    similarity_score: float
    metadata: Dict[str, Any]
```

**Integration Point**: Wraps `ContextEngineService.process_request()` as an interceptor.

**Storage**: Redis with key structure: `semantic_cache:{session_id}:{embedding_hash}`

### 2. MCP Tool Result Cache

**Purpose**: Cache MCP tool execution results to avoid redundant external calls.

**Components**:

```python
class MCPToolCache:
    """
    Caches MCP tool execution results with tool-specific TTL.
    """
    
    def __init__(
        self,
        redis_client: Redis,
        default_ttl: int = 300,
        tool_ttl_config: Dict[str, int] = None
    ):
        pass
    
    async def get_tool_result(
        self,
        tool_name: str,
        tool_args: Dict[str, Any]
    ) -> Optional[ToolResult]:
        """Get cached tool result if available and not expired."""
        pass
    
    async def set_tool_result(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        result: ToolResult,
        ttl: Optional[int] = None
    ) -> None:
        """Cache tool result with appropriate TTL."""
        pass
    
    def _compute_cache_key(
        self,
        tool_name: str,
        tool_args: Dict[str, Any]
    ) -> str:
        """Generate deterministic cache key from tool name and args."""
        pass
```

**Integration Point**: Wraps `ToolExecutor.execute()` method.

**Storage**: Redis with key structure: `tool_cache:{tool_name}:{args_hash}`

### 3. Intelligent Memory Compressor

**Purpose**: Compress conversation history while preserving key information.

**Components**:

```python
class IntelligentMemoryCompressor:
    """
    Compresses conversation history using extractive summarization
    and entity preservation.
    """
    
    def __init__(
        self,
        llm: BaseLanguageModel,
        token_counter: Callable[[str], int],
        compression_target: float = 0.6  # Target 40% reduction
    ):
        pass
    
    async def compress_history(
        self,
        messages: List[BaseMessage],
        keep_recent: int = 3
    ) -> CompressedHistory:
        """
        Compress older messages while keeping recent ones intact.
        Returns compressed summary and retained messages.
        """
        pass
    
    def _extract_entities(self, messages: List[BaseMessage]) -> List[str]:
        """Extract key entities (names, dates, facts) from messages."""
        pass
    
    def _generate_extractive_summary(
        self,
        messages: List[BaseMessage],
        entities: List[str]
    ) -> str:
        """Generate summary preserving extracted entities."""
        pass


class CompressedHistory(BaseModel):
    """Result of history compression."""
    summary: str
    retained_messages: List[BaseMessage]
    original_token_count: int
    compressed_token_count: int
    compression_ratio: float
    preserved_entities: List[str]
```

**Integration Point**: Enhances `MemoryCoordinator.build()` method.

### 4. Parallel Context Loader

**Purpose**: Load session memory, business summaries, and prefetch data concurrently.

**Components**:

```python
class ParallelContextLoader:
    """
    Loads multiple context sources in parallel to reduce latency.
    """
    
    def __init__(
        self,
        session_store: SessionMemoryStore,
        summary_store: BusinessSummaryStore,
        prefetcher: Optional[ContextPrefetcher] = None,
        timeout: float = 2.0
    ):
        pass
    
    async def load_all(
        self,
        business_id: str,
        session_id: str,
        query: str
    ) -> ParallelLoadResult:
        """
        Load session memory, summaries, and prefetched data in parallel.
        Returns results as they complete, with timeouts for slow operations.
        """
        pass
    
    async def _load_session_memory(
        self,
        business_id: str,
        session_id: str
    ) -> SessionContext:
        """Load session memory with timeout."""
        pass
    
    async def _load_business_summaries(
        self,
        business_id: str
    ) -> Optional[BusinessSummary]:
        """Load business summaries with timeout."""
        pass
    
    async def _prefetch_context(
        self,
        query: str,
        business_id: str
    ) -> Optional[PrefetchedContext]:
        """Prefetch likely needed context based on query."""
        pass


class ParallelLoadResult(BaseModel):
    """Result of parallel context loading."""
    session_context: Optional[SessionContext]
    business_summary: Optional[BusinessSummary]
    prefetched_context: Optional[PrefetchedContext]
    load_times: Dict[str, float]
    errors: List[str]
```

**Integration Point**: Replaces sequential loading in `ContextEngineService.process_request()`.

### 5. Smart Context Window Manager

**Purpose**: Intelligently select and rank context to fit within token budget.

**Components**:

```python
class SmartContextManager:
    """
    Manages context window by ranking and selecting most relevant content.
    """
    
    def __init__(
        self,
        reranker: Reranker,
        token_counter: Callable[[str], int],
        max_tokens: int = 4000
    ):
        pass
    
    async def optimize_context(
        self,
        query: str,
        chat_history: List[BaseMessage],
        summaries: Optional[str],
        tool_results: List[BaseMessage],
        resources: List[Resource]
    ) -> OptimizedContext:
        """
        Rank and select context elements to fit token budget.
        Prioritizes: recent messages > relevant history > tool results > summaries.
        """
        pass
    
    def _rank_messages(
        self,
        query: str,
        messages: List[BaseMessage]
    ) -> List[Tuple[BaseMessage, float]]:
        """Rank messages by relevance to current query."""
        pass
    
    def _truncate_tool_results(
        self,
        tool_results: List[BaseMessage],
        max_tokens: int
    ) -> List[BaseMessage]:
        """Truncate or summarize large tool results."""
        pass


class OptimizedContext(BaseModel):
    """Optimized context fitting within token budget."""
    selected_messages: List[BaseMessage]
    selected_summaries: Optional[str]
    selected_tool_results: List[BaseMessage]
    selected_resources: List[Resource]
    total_tokens: int
    ranking_scores: Dict[str, float]
```

**Integration Point**: Enhances `PromptBuilder.synthesize()` method.

### 6. Streaming Response Handler

**Purpose**: Stream LLM responses to client as they're generated.

**Components**:

```python
class StreamingResponseHandler:
    """
    Handles streaming LLM responses with proper error handling.
    """
    
    def __init__(
        self,
        llm: BaseLanguageModel,
        chunk_size: int = 50
    ):
        pass
    
    async def stream_response(
        self,
        messages: List[BaseMessage],
        config: Optional[Dict] = None
    ) -> AsyncGenerator[str, None]:
        """
        Stream LLM response chunks to client.
        Yields text chunks as they're generated.
        """
        pass
    
    async def collect_full_response(
        self,
        stream: AsyncGenerator[str, None]
    ) -> str:
        """Collect full response from stream for persistence."""
        pass
```

**Integration Point**: Wraps `llm_model.invoke()` in `ContextEngineService`.

**API Change**: Add new endpoint `POST /v1/context-engine/stream` with SSE support.

### 7. Adaptive Memory Strategy

**Purpose**: Dynamically choose memory storage based on conversation patterns.

**Components**:

```python
class AdaptiveMemoryStrategy:
    """
    Selects optimal memory storage strategy based on conversation characteristics.
    """
    
    def __init__(
        self,
        redis_store: SessionMemoryStore,
        inmemory_store: SessionMemoryStore,
        turn_threshold: int = 5
    ):
        pass
    
    def select_store(
        self,
        session_id: str,
        turn_count: int,
        conversation_age: timedelta
    ) -> SessionMemoryStore:
        """
        Select appropriate memory store based on conversation state.
        Uses in-memory for short conversations, Redis for longer ones.
        """
        pass
    
    async def migrate_if_needed(
        self,
        session_id: str,
        from_store: SessionMemoryStore,
        to_store: SessionMemoryStore
    ) -> bool:
        """Migrate session from one store to another if threshold crossed."""
        pass
```

**Integration Point**: Wraps `SessionMemoryStore` selection in `MemoryCoordinator`.

### 8. Performance Metrics Collector

**Purpose**: Track and expose performance metrics for monitoring.

**Components**:

```python
class PerformanceMetrics:
    """
    Collects and exposes performance metrics.
    """
    
    def __init__(self, redis_client: Redis):
        pass
    
    async def record_request(
        self,
        session_id: str,
        stage_timings: Dict[str, float],
        cache_hit: bool,
        token_usage: Dict[str, int]
    ) -> None:
        """Record metrics for a single request."""
        pass
    
    async def get_metrics(
        self,
        time_window: timedelta = timedelta(hours=1)
    ) -> MetricsSnapshot:
        """Get aggregated metrics for time window."""
        pass


class MetricsSnapshot(BaseModel):
    """Snapshot of performance metrics."""
    total_requests: int
    cache_hit_rate: float
    avg_response_time: float
    p95_response_time: float
    p99_response_time: float
    stage_timings: Dict[str, float]
    token_savings: int
    compression_ratio: float
```

**Integration Point**: Wraps `ContextEngineService.process_request()`.

**API**: New endpoint `GET /v1/metrics` to expose metrics.

## Data Models

### Cache Entry Models

```python
class SemanticCacheEntry(BaseModel):
    """Entry in semantic cache."""
    query_embedding: List[float]
    query_text: str
    response: str
    session_id: str
    timestamp: datetime
    access_count: int
    metadata: Dict[str, Any]


class ToolCacheEntry(BaseModel):
    """Entry in tool result cache."""
    tool_name: str
    tool_args: Dict[str, Any]
    result: ToolResult
    timestamp: datetime
    ttl: int
    hit_count: int
```

### Performance Models

```python
class RequestTiming(BaseModel):
    """Timing breakdown for a request."""
    total_time: float
    cache_check_time: float
    memory_load_time: float
    tool_execution_time: float
    context_optimization_time: float
    llm_time: float
    persistence_time: float


class CacheStatistics(BaseModel):
    """Cache performance statistics."""
    semantic_cache_hits: int
    semantic_cache_misses: int
    tool_cache_hits: int
    tool_cache_misses: int
    avg_similarity_score: float
    eviction_count: int
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Semantic cache returns equivalent responses
*For any* query and its semantically similar variant (similarity > 0.92), the cached response should be functionally equivalent to a freshly generated response for the same intent.
**Validates: Requirements 1.2**

### Property 2: Cache hit response time bound
*For any* cache hit, the total response time should be less than 100 milliseconds from request receipt to response delivery.
**Validates: Requirements 1.3**

### Property 3: Cache miss stores result
*For any* cache miss that completes successfully, the query embedding and response should be stored in the semantic cache with the correct TTL.
**Validates: Requirements 1.4**

### Property 4: Compression preserves context quality
*For any* conversation history that undergoes compression, the LLM should be able to reference key entities and facts from the compressed context with the same accuracy as the uncompressed version.
**Validates: Requirements 2.5**

### Property 5: Compression achieves target ratio
*For any* conversation history exceeding the token budget, compression should reduce token count by at least 40% while preserving the most recent 3 messages in full.
**Validates: Requirements 2.4**

### Property 6: Prefetched data reduces latency
*For any* request where prefetched data is available, the total response time should be measurably lower than equivalent requests without prefetching.
**Validates: Requirements 3.4**

### Property 7: Streaming maintains completeness
*For any* streamed response, the concatenation of all chunks should equal the full response that would be generated in non-streaming mode.
**Validates: Requirements 4.4**

### Property 8: Context optimization fits budget
*For any* optimized context, the total token count should not exceed the configured token budget while including the most relevant content.
**Validates: Requirements 5.2**

### Property 9: Tool cache prevents redundant calls
*For any* MCP tool call with identical name and arguments within the TTL window, the tool should not be executed more than once.
**Validates: Requirements 6.2**

### Property 10: Parallel loading completes faster
*For any* request requiring session memory and business summaries, parallel loading should complete in less time than sequential loading.
**Validates: Requirements 7.1**

### Property 11: Adaptive strategy selects correctly
*For any* conversation with fewer than 5 turns, the adaptive strategy should select in-memory storage; for conversations with 5 or more turns, it should select Redis storage.
**Validates: Requirements 8.1, 8.2**

### Property 12: Graceful degradation maintains availability
*For any* component failure (Redis, MongoDB, semantic cache), the system should continue processing requests and return responses, potentially with degraded performance.
**Validates: Requirements 10.1, 10.2, 10.3, 10.4**

## Error Handling

### Cache Failures

- **Semantic cache unavailable**: Fall through to normal processing, log warning
- **Embedding generation fails**: Skip cache check, process normally
- **Cache write fails**: Log error but return response to user
- **Cache eviction errors**: Log error, continue with LRU eviction

### Memory Failures

- **Redis unavailable**: Fall back to in-memory session storage
- **MongoDB unavailable**: Skip business summary loading
- **Compression fails**: Use uncompressed history with token truncation
- **Migration fails**: Continue with current store, retry on next request

### Tool Cache Failures

- **Tool cache read fails**: Execute tool normally
- **Tool cache write fails**: Log error, return result to user
- **TTL expiration during read**: Treat as cache miss, re-execute tool

### Streaming Failures

- **Client disconnects**: Cancel LLM request, clean up resources
- **LLM stream errors**: Close stream gracefully, return partial response
- **Network errors**: Retry once, fall back to non-streaming

### Performance Degradation

- **Slow cache lookups (>50ms)**: Log warning, consider cache warming
- **High eviction rate (>10%)**: Log warning, consider increasing cache size
- **Low hit rate (<30%)**: Log warning, consider adjusting similarity threshold
- **Compression ratio <30%**: Log warning, review compression strategy

## Testing Strategy

### Unit Testing

**Semantic Cache**:
- Test exact query match returns cached response
- Test similar query (0.95 similarity) returns cached response
- Test dissimilar query (0.85 similarity) returns cache miss
- Test TTL expiration removes entries
- Test LRU eviction when max entries exceeded

**Memory Compression**:
- Test compression reduces token count by target ratio
- Test recent messages preserved in full
- Test entity extraction identifies key entities
- Test compressed summary includes extracted entities

**Tool Cache**:
- Test identical tool calls return cached result
- Test different arguments cause cache miss
- Test TTL expiration triggers re-execution
- Test tool-specific TTL configuration

**Context Optimization**:
- Test token budget not exceeded
- Test recent messages prioritized
- Test relevance ranking orders correctly
- Test large tool results truncated

### Property-Based Testing

The design document specifies property-based testing using **Hypothesis** (Python's leading PBT library).

**Configuration**:
- Minimum 100 iterations per property test
- Use `@given` decorators with appropriate strategies
- Tag each test with format: `# Feature: intelligent-caching-optimization, Property {N}: {description}`

**Property 1: Semantic cache equivalence**
```python
@given(
    query=st.text(min_size=10, max_size=200),
    similarity_score=st.floats(min_value=0.92, max_value=1.0)
)
@settings(max_examples=100)
def test_semantic_cache_equivalence(query, similarity_score):
    # Feature: intelligent-caching-optimization, Property 1: Semantic cache returns equivalent responses
    pass
```

**Property 2: Cache hit latency**
```python
@given(
    query=st.text(min_size=10, max_size=200),
    session_id=st.uuids()
)
@settings(max_examples=100)
def test_cache_hit_latency(query, session_id):
    # Feature: intelligent-caching-optimization, Property 2: Cache hit response time bound
    pass
```

**Property 5: Compression ratio**
```python
@given(
    messages=st.lists(
        st.builds(HumanMessage, content=st.text(min_size=50, max_size=500)),
        min_size=10,
        max_size=50
    )
)
@settings(max_examples=100)
def test_compression_ratio(messages):
    # Feature: intelligent-caching-optimization, Property 5: Compression achieves target ratio
    pass
```

**Property 8: Token budget compliance**
```python
@given(
    messages=st.lists(st.builds(BaseMessage), min_size=5, max_size=100),
    token_budget=st.integers(min_value=1000, max_value=8000)
)
@settings(max_examples=100)
def test_token_budget_compliance(messages, token_budget):
    # Feature: intelligent-caching-optimization, Property 8: Context optimization fits budget
    pass
```

**Property 9: Tool cache deduplication**
```python
@given(
    tool_name=st.text(min_size=5, max_size=50),
    tool_args=st.dictionaries(
        keys=st.text(min_size=1, max_size=20),
        values=st.one_of(st.text(), st.integers(), st.floats())
    ),
    call_count=st.integers(min_value=2, max_value=10)
)
@settings(max_examples=100)
def test_tool_cache_deduplication(tool_name, tool_args, call_count):
    # Feature: intelligent-caching-optimization, Property 9: Tool cache prevents redundant calls
    pass
```

**Property 12: Graceful degradation**
```python
@given(
    failure_component=st.sampled_from(['redis', 'mongodb', 'semantic_cache', 'tool_cache']),
    query=st.text(min_size=10, max_size=200)
)
@settings(max_examples=100)
def test_graceful_degradation(failure_component, query):
    # Feature: intelligent-caching-optimization, Property 12: Graceful degradation maintains availability
    pass
```

### Integration Testing

- Test end-to-end request flow with caching enabled
- Test cache warming on application startup
- Test concurrent requests with cache contention
- Test memory migration from in-memory to Redis
- Test streaming response with client disconnect
- Test parallel loading with slow MongoDB
- Test metrics collection and aggregation

### Performance Testing

- Benchmark cache hit vs miss response times
- Measure compression impact on token usage
- Test cache hit rate under realistic workloads
- Measure parallel loading speedup
- Test streaming latency and throughput
- Benchmark context optimization overhead

### Load Testing

- Test cache performance under high request volume
- Test cache eviction behavior under memory pressure
- Test Redis connection pool under load
- Test streaming with many concurrent clients
- Test metrics collection overhead at scale

## Implementation Notes

### Redis Data Structures

**Semantic Cache**:
- Key: `semantic_cache:{session_id}:{embedding_hash}`
- Value: JSON serialized `SemanticCacheEntry`
- TTL: Configurable per entry (default 1 hour)
- Index: Sorted set for LRU eviction: `semantic_cache:lru`

**Tool Cache**:
- Key: `tool_cache:{tool_name}:{args_hash}`
- Value: JSON serialized `ToolCacheEntry`
- TTL: Tool-specific (default 5 minutes)

**Metrics**:
- Key: `metrics:{timestamp_bucket}`
- Value: Hash of metric name to value
- TTL: 24 hours

### Embedding Model

Use **sentence-transformers/all-MiniLM-L6-v2** for semantic cache:
- Fast inference (<10ms on CPU)
- Good semantic similarity performance
- 384-dimensional embeddings (compact)
- Can be upgraded to larger model if needed

### Token Counting

Use **tiktoken** library for accurate token counting:
- Matches OpenAI's tokenization
- Fast C implementation
- Supports multiple model encodings

### Configuration

Add to `context_engine_config.yaml`:

```yaml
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
    token_threshold: 0.8  # Trigger at 80% of budget
    compression_target: 0.6  # Target 40% reduction
    keep_recent_messages: 3
  
  parallel_loading:
    enabled: true
    timeout_seconds: 2.0
  
  streaming:
    enabled: true
    chunk_size: 50
  
  adaptive_memory:
    enabled: true
    turn_threshold: 5
    migration_enabled: true

performance:
  max_context_tokens: 4000
  metrics_enabled: true
  metrics_retention_hours: 24
```

### Deployment Considerations

- **Redis**: Use Redis Cluster for high availability
- **Embeddings**: Consider GPU instance for high-volume deployments
- **Monitoring**: Integrate with existing Langfuse observability
- **Rollout**: Feature flag each optimization for gradual rollout
- **Fallbacks**: Ensure all caching layers can be disabled via config
