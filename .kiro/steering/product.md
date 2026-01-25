# Product Overview

## OmInsights Context Engine

A FastAPI-based MCP (Model Context Protocol) client service that provides intelligent context retrieval and processing for AI applications.

### Purpose
- Exposes MCP servers as a REST API for clients to consume
- Manages conversation context, session memory, and long-term summaries
- Integrates with LLMs (via LangChain) to synthesize intelligent responses
- Handles multi-turn conversations with memory coordination

### Key Features
- **Session Memory Management**: In-memory or Redis-backed session storage with TTL
- **Long-term Summaries**: MongoDB-backed persistent summaries of conversations
- **MCP Tool Integration**: Dynamically loads and executes MCP tools
- **LLM Integration**: Uses LangChain with OpenAI/Bedrock models
- **Observability**: Langfuse logging and tracing support
- **AWS Integration**: Bedrock embeddings, DynamoDB, S3, SQS support

### API Endpoints
- `POST /v1/context-engine`: Main request handler
- `GET /health`: Health check
- `GET /version`: Version info
