#!/bin/bash
# Start Context Engine Server

# Set environment variables via the caller's shell or a secret manager-backed export step.
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY before running this script}"
export LANGFUSE_PUBLIC_KEY="${LANGFUSE_PUBLIC_KEY:-}"
export LANGFUSE_SECRET_KEY="${LANGFUSE_SECRET_KEY:-}"
export LANGFUSE_HOST="${LANGFUSE_HOST:-https://us.cloud.langfuse.com}"

# Start the server
uvicorn context_engine.app:app --host 0.0.0.0 --port 8000 --reload
