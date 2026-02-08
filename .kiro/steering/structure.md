# Project Structure

## Directory Organization (Updated Feb 2026)

```
context_engine/                    # Main application package
├── api/                           # API routers
│   └── routers/                   # FastAPI route handlers
├── cache/                         # Caching layer
│   ├── cache_interceptor.py       # Semantic cache wrapper for service
│   ├── mcp_tool_cache.py          # Tool result caching
│   └── semantic_cache.py          # Query-response semantic cache
├── client/                        # MCP client integration
│   └── mcp/                       # MCP protocol client
│       ├── interfaces/            # MCP-INTERNAL protocols (not main pipeline)
│       │   └── interfaces.py      # ToolLoader, ToolSelector, etc.
│       ├── observability/         # MCP tracing
│       │   └── tracer_adapter.py
│       ├── client.py              # MCPClient (implements ToolExecutorProtocol)
│       ├── models.py              # ToolStageResult, etc.
│       ├── postprocessors.py      # Tool result filtering
│       ├── tool_executor.py       # ToolInvoker
│       ├── tool_loader.py         # MCPToolLoader
│       ├── tool_selector.py       # LLMToolSelector
│       └── transport.py           # MultiServerTransport
├── config/                        # Configuration
│   ├── context_engine_config.yaml # Main YAML config
│   ├── cache_config.py            # Cache settings
│   └── validator.py               # Config validation
├── core/                          # CONTRACTS (no dependencies)
│   ├── interfaces.py              # Main pipeline protocols
│   └── phases.py                  # Phase protocols (PreLLM, LLM, PostLLM)
├── di/                            # WIRING (heavy dependencies)
│   ├── container_manager.py       # Singleton container lifecycle
│   ├── core_infra_container.py    # Base infrastructure
│   ├── context_engine_container.py # Feature container
│   └── mcp_client_container.py    # MCP sub-container
├── exceptions/                    # Domain exceptions
│   ├── base.py                    # ContextEngineException
│   ├── configuration.py           # ConfigurationError
│   ├── service.py                 # LLMInvocationError, etc.
│   └── registration.py            # Error code registration
├── fusion/                        # Context assembly & prompt building
│   ├── mcp_context_assembler.py   # DefaultMCPContextAssembler
│   ├── message_builder.py         # DefaultMessageBuilder
│   ├── prompt_builder.py          # PromptBuilder (uses SmartContextManager)
│   └── smart_context_manager.py   # Token budget optimization
├── memory/                        # Memory management
│   ├── business_memory/           # Long-term (MongoDB)
│   │   └── business_memory_store.py
│   ├── session_memory/            # Short-term (Redis/InMemory)
│   │   ├── session_memory_store.py      # Abstract interface
│   │   ├── inmemory_session_memory_store.py
│   │   └── redis_session_memory_store.py
│   ├── compression_strategy.py    # DefaultCompressionStrategy
│   ├── context_loader.py          # ContextLoader (implements protocol)
│   ├── intelligent_compressor.py  # Entity-preserving compression
│   ├── langchain_history_adapter.py
│   ├── parallel_context_loader.py # ParallelContextLoader
│   └── persistence_coordinator.py # PersistenceCoordinator
├── metrics/                       # Performance tracking
│   └── performance_metrics.py
├── models/                        # Data models
│   ├── business_context.py        # BusinessContext
│   ├── cache_models.py            # CacheStats, etc.
│   ├── context_loading.py         # ParallelLoadResult
│   ├── mcp_context.py             # MCPContext
│   ├── mcp_response.py            # Response models
│   ├── phase_results.py           # PreLLMResult, LLMResult
│   ├── request.py                 # Request schema
│   └── session.py                 # SessionContext, ChatMessage
├── observability/                 # Telemetry
│   └── telemetry_coordinator.py   # TelemetryCoordinator
├── phases/                        # Phase implementations
│   ├── pre_llm/
│   │   ├── __init__.py
│   │   └── default_pre_llm_phase.py
│   ├── llm/
│   │   ├── __init__.py
│   │   └── default_llm_phase.py
│   └── post_llm/
│       ├── __init__.py
│       └── default_post_llm_phase.py
├── resources/                     # Static resource loading
│   └── resource_loader.py
├── service/                       # Business logic
│   └── context_engine_service.py  # Lean orchestrator (~80 lines)
├── tests/                         # Integration tests
│   └── test_mcp_integration.py    # Run with PYTHONPATH=.
├── app.py                         # FastAPI application
└── handler.py                     # Request handler entry point

shared_layer/                      # Shared utilities (cross-repo)
├── adapters/
│   └── mongodb_adapter.py
├── aws/
│   ├── adapters/                  # AWS service adapters
│   └── utils/                     # AWS utilities
├── cache/
│   └── base_cache.py
├── exceptions/
│   ├── base.py                    # OmInsightsException
│   └── ...
├── logging/
│   ├── structured_logger.py
│   └── ...
├── model/
│   └── response.py
├── repository/
│   └── mongodb_repository.py
├── core_container.py              # SharedLayer DI
└── aws_clients.py                 # AWS client initialization
```

## Key Architectural Patterns

### Phase-Based Pipeline
```
Request → PreLLMPhase → LLMPhase → PostLLMPhase → Response
              │             │            │
              │             │            └── Async persistence (fire-and-forget)
              │             └── LLM invocation with timeout
              └── Context loading, MCP tools, prompt building
```

### Protocol-First Design
- `core/interfaces.py` - Main pipeline contracts
- `core/phases.py` - Phase contracts
- All implementations explicitly inherit from protocols
- IntelliJ shows "implements" relationship

### DI Container Hierarchy
```
CoreInfraContainer (base infra)
        │
        └── ContextEngineContainer (feature)
                │
                └── MCPClientContainer (sub-container)
```

### Request Flow
```
FastAPI Handler
    ↓
handler.process_request()
    ↓
ContextEngineService.process_request()
    ↓
PreLLMPhase.execute()
    ├── ContextLoader.load_session_context()
    ├── ParallelContextLoader.load_all()
    ├── MCPContextAssembler.assemble()
    ├── MCPClient.run_tools_async()
    └── PromptBuilder.synthesize()
    ↓
LLMPhase.execute()
    └── LLM.invoke() with timeout
    ↓
PostLLMPhase.execute()
    └── PersistenceCoordinator.persist_turn_async() (background)
    ↓
Return response immediately
```

## Code Organization Principles

- **core/** - Pure abstractions, no dependencies
- **di/** - Heavy dependencies, wiring only
- **phases/** - Phase implementations
- **fusion/** - Context assembly and prompt building
- **memory/** - All memory management
- **models/** - All data models (never inline)
- **client/mcp/** - MCP client with its own internal interfaces
