#!/bin/bash
# Start Context Engine Server

# Set environment variables
export LANGFUSE_PUBLIC_KEY="pk-lf-a542ae02-9dba-4a3a-9acb-41d807fe4d5f"
export LANGFUSE_SECRET_KEY="sk-lf-2604570e-9836-4e71-a480-aceb1d36e21e"
export LANGFUSE_HOST="https://us.cloud.langfuse.com"
export OPENAI_API_KEY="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"

# Start the server
uvicorn context_engine.app:app --host 0.0.0.0 --port 8000 --reload
