#!/bin/bash
# Start Context Engine Server

# Set environment variables via the caller's shell or a secret manager-backed export step.
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY before running this script}"

# Start the server
uvicorn context_engine.app:app --host 0.0.0.0 --port 8000 --reload
