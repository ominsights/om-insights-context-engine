# context_engine/api/routers/query.py
"""Query endpoints for Context Engine."""

from datetime import timedelta

from fastapi import APIRouter, Request as FastAPIRequest
from fastapi.responses import JSONResponse

from context_engine.di.container_manager import ContainerManager
from context_engine.handler import process_request
from context_engine.models.mcp_response import MCPResponse
from context_engine.models.request import Request
from context_engine.exceptions import ServiceError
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


@router.get("/v1/metrics")
@api_handler(debug=False)
async def get_metrics(request: FastAPIRequest, hours: int = 1):
    """
    Get performance metrics for the specified time window.

    Args:
        hours: Time window in hours (default: 1, max: 24)
    """
    trace_id = request.state.trace_id
    logger.info(f"[{trace_id}] Metrics request for {hours} hour(s)")

    hours = max(1, min(hours, 24))

    container = ContainerManager.get_container()

    if not hasattr(container, "performance_metrics"):
        raise ServiceError(
            message="Metrics collection is not enabled",
            details={"trace_id": trace_id},
            stage="metrics_retrieval",
            component="PerformanceMetrics",
        )

    performance_metrics = container.performance_metrics()
    time_window = timedelta(hours=hours)
    metrics = await performance_metrics.get_metrics(time_window)

    return JSONResponse(
        content={
            "success": True,
            "time_window_hours": hours,
            "metrics": metrics.model_dump(),
            "trace_id": trace_id,
        }
    )
