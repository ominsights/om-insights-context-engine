# Product Overview

## OmInsights Context Engine

A FastAPI-based MCP (Model Context Protocol) client service that provides intelligent context retrieval and processing for AI applications.

### Purpose
- Exposes MCP servers as a REST API for clients to consume
- Manages conversation context, session memory, and long-term summaries
- Integrates with LLMs (via LangChain) to synthesize intelligent responses
- Handles multi-turn conversations with memory coordination

### Architecture (Phase-Based Pipeline)

The engine uses a clean three-phase pipeline for processing:

```
Request → PreLLMPhase → LLMPhase → PostLLMPhase → Response
```

1. **Pre-LLM Phase**: Context loading, MCP tool execution, prompt building
2. **LLM Phase**: Language model invocation with timeout handling
3. **Post-LLM Phase**: Async persistence (fire-and-forget, non-blocking)

Each phase is injectable via protocols, enabling easy extension and testing.

### Key Features
- **Phase-Based Pipeline**: Clean separation of concerns with injectable phases
- **Session Memory Management**: Redis-backed (or in-memory fallback) session storage with TTL
- **Long-term Summaries**: MongoDB-backed persistent summaries with session restoration
- **MCP Tool Integration**: Dynamically loads and executes MCP tools per business
- **Smart Context Management**: Token budget optimization with relevance scoring
- **Memory Compression**: Unified compress+rollup strategy (75% cost reduction)
- **Semantic Caching**: Query-response caching with similarity matching
- **LLM Integration**: LangChain with OpenAI/Bedrock models
- **Observability**: Langfuse logging and tracing support
- **AWS Integration**: Bedrock embeddings, DynamoDB, S3, SQS support

### Memory Management

- **Session Memory**: Redis with TTL, automatic restoration from MongoDB if expired
- **Rolling Summary**: Updated every N turns, preserves conversation continuity
- **Business Summary**: Periodic persistence to MongoDB for long-term context
- **Compression**: Entity-preserving compression when token budget > 80%

### API Endpoints
- `POST /v1/context-engine`: Main request handler
- `GET /health`: Health check
- `GET /version`: Version info
