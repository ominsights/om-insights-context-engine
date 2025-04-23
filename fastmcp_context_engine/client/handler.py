# The main entry point that receives the frontend event.
#
# 🧠This file serves as the interface for handling incoming requests from the frontend.
#
# Depending on your deployment setup, this could be:
#   • An AWS Lambda function, where the entry point is the lambda_handler(event, context).
#   • A FastAPI endpoint, such as a POST /ask endpoint.
#
# Responsibilities:
#   • Accept and parse the frontend payload, which includes the query and any associated metadata.
#   • Validate the request using the OmniQueryEvent model to ensure all required fields are present and correct.
#   • Trigger session loading or creation to manage user sessions effectively.
#   • Call mcp_client.send() to forward the request to the MCP mcp_server for processing.
#   • Format and return the final response back to the frontend, ensuring it meets the expected format and content.
# fastmcp_context_engine/mcp_server/client/handler.py

import json

from fastmcp_context_engine.di.context_engine_container import ContextEngineContainer
from fastmcp_context_engine.models.mcp_request import MCPRequest


def process_request(mcp_request: MCPRequest) -> dict:
    """
    Handle the incoming request:
    - Pass to ContextEngineService
    - Returns response dict
    """

    container = ContextEngineContainer()
    service = container.context_engine_service()

    response = service.process_request(mcp_request)

    return response