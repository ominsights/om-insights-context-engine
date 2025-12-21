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
# context_engine/mcp_server/client/handler.py

from typing import AsyncGenerator
from context_engine.di.container_manager import ContainerManager
from context_engine.models.request import Request


async def process_request(request: Request, trace_id: str = None) -> dict:
    """
    Handle the incoming request:
    - Pass to ContextEngineService
    - Returns response dict
    
    Args:
        request: The incoming request model
        trace_id: Optional trace ID for request tracking
        
    Returns:
        Response dictionary from the service layer
        
    Raises:
        Domain-specific exceptions that will be translated to HTTP responses
        by the FastAPI exception handlers
    """

    container = ContainerManager.get_container()
    service = await container.context_engine_service()

    response =  service.process_request(request, trace_id=trace_id)

    return response


async def process_streaming_request(
    request: Request,
    trace_id: str = None
) -> AsyncGenerator[str, None]:
    """
    Handle the incoming streaming request:
    - Pass to ContextEngineService with streaming enabled
    - Yields response chunks as they're generated
    
    Args:
        request: The incoming request model
        trace_id: Optional trace ID for request tracking
        
    Yields:
        str: Response chunks as they're generated
        
    Raises:
        Domain-specific exceptions that will be translated to HTTP responses
        by the FastAPI exception handlers
    """
    container = ContainerManager.get_container()
    service = await container.context_engine_service()
    
    # Stream response chunks
    async for chunk in service.process_request_streaming(request, trace_id=trace_id):
        yield chunk