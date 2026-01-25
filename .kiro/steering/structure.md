# Project Structure

## Directory Organization

```
context_engine/                    # Main application package
├── agents/                        # AI agent implementations
│   ├── agent_factory.py          # Factory for creating agents
│   ├── compression_agent.py       # Context compression logic
│   ├── planner_agent.py           # Planning/orchestration agent
│   └── summarizer_agent.py        # Summarization agent
├── client/                        # MCP client integration
│   └── mcp/                       # MCP protocol client
│       ├── client.py              # Main MCP client
│       ├── message_builder.py     # Message construction
│       ├── models.py              # MCP data models
│       ├── tool_executor.py       # Tool execution logic
│       ├── tool_loader.py         # Dynamic tool loading
│       ├── tool_selector.py       # Tool selection strategy
│       ├── transport.py           # MCP transport layer
│       ├── postprocessors.py      # Response post-processing
│       └── observability/         # Tracing/logging
├── config/                        # Configuration management
│   ├── context_engine_config.yaml # Main YAML config
│   └── env.py                     # Environment variable handling
├── di/                            # Dependency injection containers
│   ├── context_engine_container.py # Main DI container
│   └── mcp_client_container.py    # MCP sub-container
├── fusion/                        # Context fusion & synthesis
│   ├── context_fuser.py           # Context merging logic
│   ├── prompt_builder.py          # LLM prompt construction
│   └── reranker.py                # Result reranking
├── memory/                        # Memory management
│   ├── compressor.py              # Memory compression
│   ├── summarizer.py              # Summary generation
│   ├── memory_coordinator.py      # Memory orchestration
│   ├── langchain_history_adapter.py # LangChain integration
│   ├── business_memory/           # Long-term business context
│   │   └── business_memory_store.py
│   └── session_memory/            # Session-scoped memory
│       ├── session_memory_store.py # Abstract interface
│       ├── inmemory_session_memory_store.py
│       └── redis_session_memory_store.py
├── models/                        # Data models & schemas
│   ├── request.py                 # Request schema
│   ├── mcp_response.py            # Response schema
│   ├── mcp_context.py             # Internal context model
│   ├── session.py                 # Session model
│   └── tool_schema.py             # Tool schema definitions
├── resources/                     # Static resource management
│   └── resource_loader.py         # Load resources from storage
├── service/                       # Business logic services
│   └── context_engine_service.py  # Main orchestration service
├── infrastructure/                # Infrastructure/deployment
│   ├── api_gateway.py             # API Gateway config
│   ├── bedrock_stack.py           # Bedrock setup
│   ├── fastapi_stack.py           # FastAPI setup
│   └── observability_stack.py     # Observability setup
├── utils/                         # Utility functions
│   ├── date_utils.py              # Date/time helpers
│   └── dict_utils.py              # Dictionary helpers
├── tests/                         # Test suite
│   ├── test_mcp_integration.py    # MCP integration tests
│   └── test_mcp_client_integration.py
├── app.py                         # FastAPI application entry point
└── handler.py                     # Request handler (Lambda/FastAPI)

shared_layer/                      # Shared utilities across services
├── adapters/                      # External service adapters
│   └── mongodb_adapter.py
├── aws/                           # AWS-specific utilities
│   ├── adapters/                  # AWS service adapters
│   │   ├── aoss_adapter.py        # OpenSearch Serverless
│   │   ├── bedrock_adapter.py     # Bedrock LLM
│   │   ├── dynamodb_adapter.py    # DynamoDB
│   │   ├── s3_adapter.py          # S3 storage
│   │   └── sqs_adapter.py         # SQS messaging
│   └── utils/                     # AWS utilities
│       ├── auth_util.py           # Authentication
│       └── efs_util.py            # EFS utilities
├── exceptions/                    # Exception handling
│   ├── error_handler.py
│   └── exception_handler.py
├── logging/                       # Logging infrastructure
│   ├── logger.py                  # Base logger
│   ├── langfuse_logger.py         # Langfuse integration
│   ├── langfuse_util.py           # Langfuse utilities
│   └── string_util.py             # String formatting
├── model/                         # Shared data models
│   ├── response.py                # Response wrapper
│   └── DynamoDBSerializable.py    # DynamoDB serialization
├── repository/                    # Data access layer
│   ├── aoss_repository.py
│   ├── bedrock_repository.py
│   ├── dynamo_repository.py
│   └── mongodb_repository.py
├── cache/                         # Caching utilities
├── core_container.py              # Core DI container
└── aws_clients.py                 # AWS client initialization
```

## Key Architectural Patterns

### Layered Architecture
1. **Handler Layer** (`handler.py`): Entry point for requests
2. **Service Layer** (`ContextEngineService`): Business logic orchestration
3. **Client Layer** (`MCPClient`): External service communication
4. **Memory Layer**: Session and long-term memory management
5. **Adapter Layer**: AWS and external service integrations

### Dependency Injection
- All services use constructor injection via `dependency-injector`
- Containers define singleton instances
- `ContextEngineContainer` is the main DI root
- `MCPClientContainer` handles MCP-specific dependencies

### Request Flow
```
FastAPI Handler
    ↓
handler.process_request()
    ↓
ContextEngineService.process_request()
    ↓
MemoryCoordinator (load session + summaries)
    ↓
MCPClient.run_tools() (execute MCP tools)
    ↓
PromptBuilder.synthesize() (assemble LLM prompt)
    ↓
LLM.invoke() (generate response)
    ↓
MemoryCoordinator.after_turn() (persist memory)
    ↓
SummaryStore.update_summaries() (long-term storage)
```

### Memory Management
- **Session Memory**: Short-term conversation history (Redis or in-memory)
- **Business Memory**: Long-term summaries (MongoDB)
- **MemoryCoordinator**: Orchestrates loading and persistence

### Configuration
- YAML-based configuration in `context_engine/config/`
- Environment variables override YAML values
- Loaded via `dependency-injector` providers

## Code Organization Principles

- **Separation of Concerns**: Each module has a single responsibility
- **Adapter Pattern**: AWS and external services via adapters
- **Factory Pattern**: Agent creation via `AgentFactory`
- **Strategy Pattern**: Tool selection and memory store strategies
- **Singleton Pattern**: Services and repositories are singletons
- **Interface Segregation**: Abstract base classes for extensibility

## Testing Structure

- Tests in `context_engine/tests/`
- Integration tests for MCP client
- Async test support via pytest-asyncio
- Run with: `pytest` or `pytest -v`
