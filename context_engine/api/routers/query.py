# context_engine/api/routers/query.py
"""Query endpoints for Context Engine."""

from fastapi import APIRouter, Request as FastAPIRequest

from context_engine.handler import process_request
from context_engine.models.mcp_response import MCPResponse
from context_engine.models.request import Request
from shared_layer.exceptions import api_handler
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")

router = APIRouter(tags=["query"])


@router.post("/v1/context-engine", response_model=MCPResponse)
@api_handler(debug=False)
async def context_engine_handler(mcp_request: Request, request: FastAPIRequest):
    """
    Main query endpoint for Context Engine.

    Flow: PRE-LLM → LLM → POST-LLM (background)
    """
    trace_id = request.state.trace_id
    logger.info(f"[{trace_id}] Incoming request received")

    response = await process_request(mcp_request, trace_id)

    return MCPResponse(success=True, data=response)
