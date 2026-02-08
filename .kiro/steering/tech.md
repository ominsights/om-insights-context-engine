# Tech Stack & Build System

## Core Technologies

### Language & Runtime
- **Python**: 3.11+
- **Package Manager**: `uv` (fast Python package manager)

### Web Framework
- **FastAPI**: 0.115.12 - Modern async web framework
- **Uvicorn**: 0.34.1 - ASGI server
- **Starlette**: 0.46.2 - Underlying web toolkit

### AI/LLM Integration
- **LangChain**: 0.3.23 - LLM orchestration framework
- **LangChain-Core**: 0.3.55 - Core abstractions
- **LangChain-OpenAI**: 0.3.14 - OpenAI integration
- **LangGraph**: 0.3.33 - Agent/workflow orchestration
- **MCP**: 1.6.0 - Model Context Protocol client
- **FastMCP**: 2.2.1 - FastAPI MCP integration
- **Anthropic**: 0.49.0 - Anthropic API client
- **OpenAI**: 1.76.0 - OpenAI API client
- **Tiktoken**: 0.9.0 - Token counting

### Data & Storage
- **PyMongo**: 4.14.0 - MongoDB driver for long-term summaries
- **Redis**: 4.0.0+ - Session memory cache
- **Valkey-Glide**: 2.0.1 - Valkey client (Redis-compatible)
- **FakeRedis**: 2.10.0+ - In-memory Redis for testing/fallback

### AWS Services
- **Boto3**: 1.37.38 - AWS SDK
- **Botocore**: 1.37.38 - AWS core library
- **Bedrock**: LLM embeddings and inference
- **Lambda Powertools**: 3.11.0 - AWS Lambda utilities

### Observability & Logging
- **Langfuse**: 3.2.4 - LLM observability and tracing
- **AWS Lambda Powertools**: Structured logging

### Dependency Injection
- **dependency-injector**: 4.46.0 - DI container pattern

### Testing
- **pytest**: 8.3.5 - Test framework
- **pytest-asyncio**: 0.21.0+ - Async test support
- **Hypothesis**: 6.0.0+ - Property-based testing

### Configuration
- **PyYAML**: 6.0.2 - YAML config parsing
- **Pydantic**: 2.11.3 - Data validation
- **Pydantic-Settings**: 2.8.1 - Settings management
- **python-dotenv**: 1.1.0 - Environment variables

### Semantic Search
- **Sentence-Transformers**: 2.2.0+ - Embedding models for semantic cache

## Build & Development Commands

### Setup
```bash
# Install dependencies
uv pip install -r requirements.txt

# Or using pyproject.toml
uv sync
```

### Running the Application
```bash
# Start FastAPI server
uvicorn context_engine.app:app --reload --host 0.0.0.0 --port 8000

# Production
uvicorn context_engine.app:app --host 0.0.0.0 --port 8000
```

### Testing
```bash
# Integration tests (preferred method)
PYTHONPATH=. python3 context_engine/tests/test_mcp_integration.py

# Run all tests with pytest
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest context_engine/tests/test_mcp_integration.py
```

### Configuration
- Main config: `context_engine/config/context_engine_config.yaml`
- Environment setup: `set_env.sh`
- Load environment: `source set_env.sh`

## Project Structure Patterns

### Dependency Injection (Hierarchical Containers)
```
CoreInfraContainer (base infrastructure)
        │
        └── ContextEngineContainer (feature container)
                │
                └── MCPClientContainer (sub-container)
```

- Uses `dependency-injector` containers for IoC
- Base container: `CoreInfraContainer` - shared infrastructure
- Feature container: `ContextEngineContainer` - extends base
- Sub-container: `MCPClientContainer` - MCP-specific components
- Singleton pattern for services

### Configuration Management
- YAML-based configuration
- Environment variable overrides
- Config loaded via `providers.Configuration().from_yaml()`

### Async/Await
- FastAPI uses async handlers
- pytest configured with `asyncio_default_fixture_loop_scope = "function"`
- All I/O operations should be async-compatible
- Use `asyncio.wait_for()` for timeouts on external calls

## Key Dependencies Notes

- **MCP >= 1.6.0, < 2.0.0**: Strict version constraint
- **Bedrock**: Requires AWS credentials and region configuration
- **MongoDB**: Connection string in config (PyMongo 4.14.0)
- **Redis**: Optional, falls back to in-memory store (FakeRedis)
- **OpenAI API Key**: Required in config for LLM operations
- **Sentence-Transformers**: Required for semantic cache embeddings
