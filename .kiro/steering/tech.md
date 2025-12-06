# Tech Stack & Build System

## Core Technologies

### Language & Runtime
- **Python**: 3.11+
- **Package Manager**: `uv` (fast Python package manager)

### Web Framework
- **FastAPI**: 0.115.12 - Modern async web framework
- **Uvicorn**: 0.34.0 - ASGI server
- **Starlette**: 0.46.2 - Underlying web toolkit

### AI/LLM Integration
- **LangChain**: 0.3.23 - LLM orchestration framework
- **LangChain-OpenAI**: 0.3.14 - OpenAI integration
- **LangGraph**: 0.3.31 - Agent/workflow orchestration
- **MCP**: 1.6.0 - Model Context Protocol client
- **FastMCP**: 2.2.1 - FastAPI MCP integration
- **Anthropic**: 0.49.0 - Anthropic API client

### Data & Storage
- **MongoDB**: 4.14.0 - Long-term summaries storage
- **Redis/Valkey**: 4.0.0+ - Session memory cache
- **DynamoDB**: AWS adapter for structured data
- **S3**: AWS adapter for file storage

### AWS Services
- **Boto3**: 1.37.38 - AWS SDK
- **Bedrock**: LLM embeddings and inference
- **Lambda Powertools**: 3.11.0 - AWS Lambda utilities
- **AOSS**: Amazon OpenSearch Serverless

### Observability & Logging
- **Langfuse**: 3.2.4 - LLM observability
- **AWS Lambda Powertools**: Structured logging

### Dependency Injection
- **dependency-injector**: 4.46.0 - DI container pattern

### Testing
- **pytest**: 8.3.5 - Test framework
- **pytest-asyncio**: Async test support

### Configuration
- **PyYAML**: 6.0.2 - YAML config parsing
- **Pydantic**: 2.11.3 - Data validation
- **python-dotenv**: 1.1.0 - Environment variables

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
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest context_engine/tests/test_mcp_integration.py

# Run with coverage
pytest --cov=context_engine
```

### Configuration
- Main config: `context_engine/config/context_engine_config.yaml`
- Environment setup: `set_env.sh`
- Load environment: `source set_env.sh`

## Project Structure Patterns

### Dependency Injection
- Uses `dependency-injector` containers for IoC
- Main container: `ContextEngineContainer`
- Sub-container: `MCPClientContainer`
- Singleton pattern for services

### Configuration Management
- YAML-based configuration
- Environment variable overrides
- Config loaded via `providers.Configuration().from_yaml()`

### Async/Await
- FastAPI uses async handlers
- pytest configured with `asyncio_default_fixture_loop_scope = "function"`
- All I/O operations should be async-compatible

## Key Dependencies Notes

- **MCP >= 1.6.0, < 2.0.0**: Strict version constraint
- **Bedrock**: Requires AWS credentials and region configuration
- **MongoDB**: Connection string in config
- **Redis**: Optional, falls back to in-memory store
- **OpenAI API Key**: Required in config for LLM operations
