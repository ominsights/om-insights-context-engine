from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import uuid
import logging

from context_engine.handler import process_request, process_streaming_request
from context_engine.models.request import Request
from context_engine.models.mcp_response import MCPResponse
from context_engine.di.container_manager import ContainerManager
from context_engine.exceptions import (
    ContextEngineException,
    ValidationError,
    ConfigurationError,
    ServiceError,
    MCPExecutionError,
    MemoryError,
    PromptBuildingError,
    ExternalServiceError,
    MongoDBError,
    RedisError,
    BedrockError,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="OmInsights - MCP Client API",
    version="1.0.0",
)


@app.on_event("startup")
async def startup_event():
    """
    Initialize the DI container at application startup.
    
    This ensures the container is created once and reused across all requests,
    maintaining proper singleton behavior for services.
    """
    logger.info("Initializing DI container...")
    ContainerManager.initialize()
    logger.info("DI container initialized successfully")

# Optional CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_trace_id(request: FastAPIRequest, call_next):
    request.state.trace_id = str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Trace-Id"] = request.state.trace_id
    return response


# Exception Handlers

@app.exception_handler(ValidationError)
async def validation_error_handler(request: FastAPIRequest, exc: ValidationError):
    """Handle validation errors with 400 Bad Request."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] Validation error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=400,
        content={
            "success": False,
            "error": exc.message,
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(ConfigurationError)
async def configuration_error_handler(request: FastAPIRequest, exc: ConfigurationError):
    """Handle configuration errors with 500 Internal Server Error."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] Configuration error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Configuration error occurred",
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(MCPExecutionError)
async def mcp_execution_error_handler(request: FastAPIRequest, exc: MCPExecutionError):
    """Handle MCP execution errors with 500 Internal Server Error."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] MCP execution error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": exc.message,
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(MemoryError)
async def memory_error_handler(request: FastAPIRequest, exc: MemoryError):
    """Handle memory errors with 500 Internal Server Error."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] Memory error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": exc.message,
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(PromptBuildingError)
async def prompt_building_error_handler(request: FastAPIRequest, exc: PromptBuildingError):
    """Handle prompt building errors with 500 Internal Server Error."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] Prompt building error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": exc.message,
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(ServiceError)
async def service_error_handler(request: FastAPIRequest, exc: ServiceError):
    """Handle generic service errors with 500 Internal Server Error."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] Service error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": exc.message,
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(MongoDBError)
async def mongodb_error_handler(request: FastAPIRequest, exc: MongoDBError):
    """Handle MongoDB errors with 503 Service Unavailable."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] MongoDB error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=503,
        content={
            "success": False,
            "error": "Database service unavailable",
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(RedisError)
async def redis_error_handler(request: FastAPIRequest, exc: RedisError):
    """Handle Redis errors with 503 Service Unavailable."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] Redis error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=503,
        content={
            "success": False,
            "error": "Cache service unavailable",
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(BedrockError)
async def bedrock_error_handler(request: FastAPIRequest, exc: BedrockError):
    """Handle Bedrock errors with 503 Service Unavailable."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] Bedrock error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=503,
        content={
            "success": False,
            "error": "LLM service unavailable",
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(ExternalServiceError)
async def external_service_error_handler(request: FastAPIRequest, exc: ExternalServiceError):
    """Handle generic external service errors with 503 Service Unavailable."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] External service error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=503,
        content={
            "success": False,
            "error": "External service unavailable",
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(ContextEngineException)
async def context_engine_exception_handler(request: FastAPIRequest, exc: ContextEngineException):
    """Handle generic Context Engine exceptions with 500 Internal Server Error."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.error(f"[{trace_id}] Context Engine error: {exc.message}", extra={"details": exc.details})
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": exc.message,
            "details": exc.details,
            "trace_id": trace_id,
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: FastAPIRequest, exc: Exception):
    """Handle unexpected exceptions with 500 Internal Server Error."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    logger.exception(f"[{trace_id}] Unexpected error: {str(exc)}")
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "An unexpected error occurred",
            "details": {},
            "trace_id": trace_id,
        },
    )


@app.post("/v1/context-engine", response_model=MCPResponse)
async def context_engine_handler(
    mcp_request: Request,
    request: FastAPIRequest
):
    """
    API handler for OmInsights MCP Context Engine.
    
    Exceptions are handled by registered exception handlers that translate
    domain exceptions to appropriate HTTP responses with trace IDs.
    """
    trace_id = request.state.trace_id
    logger.info(f"[{trace_id}] Incoming request received")

    response = await process_request(mcp_request, trace_id)

    return MCPResponse(success=True, data=response)


@app.post("/v1/context-engine/stream")
async def context_engine_streaming_handler(
    mcp_request: Request,
    request: FastAPIRequest
):
    """
    Streaming API handler for OmInsights MCP Context Engine.
    
    This endpoint streams LLM responses using Server-Sent Events (SSE),
    allowing clients to receive response chunks as they're generated.
    
    The response format follows SSE specification:
    - Each chunk is prefixed with "data: "
    - Chunks are separated by double newlines
    - Stream ends with "data: [DONE]"
    
    Handles client disconnects gracefully by canceling the LLM request
    and cleaning up resources.
    
    Args:
        mcp_request: The incoming request model
        request: FastAPI request object with trace_id
        
    Returns:
        StreamingResponse: SSE stream of response chunks
        
    Raises:
        Domain-specific exceptions handled by exception handlers
    """
    trace_id = request.state.trace_id
    logger.info(f"[{trace_id}] Incoming streaming request received")
    
    async def generate_sse_stream():
        """
        Generate Server-Sent Events stream.
        
        Yields SSE-formatted chunks and handles errors gracefully.
        """
        try:
            async for chunk in process_streaming_request(mcp_request, trace_id):
                # Format as SSE event
                yield f"data: {chunk}\n\n"
            
            # Send completion marker
            yield "data: [DONE]\n\n"
            
        except GeneratorExit:
            # Client disconnected
            logger.warning(f"[{trace_id}] Client disconnected during streaming")
            raise
            
        except Exception as e:
            # Stream error - send error event and close
            logger.error(f"[{trace_id}] Streaming error: {str(e)}")
            yield f"data: [ERROR: {str(e)}]\n\n"
    
    return StreamingResponse(
        generate_sse_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Trace-Id": trace_id,
        }
    )


@app.get("/v1/metrics")
async def get_metrics(
    request: FastAPIRequest,
    hours: int = 1
):
    """
    Get performance metrics for the specified time window.
    
    Args:
        request: FastAPI request object
        hours: Time window in hours (default: 1, max: 24)
        
    Returns:
        JSON response with aggregated metrics including:
        - Total requests
        - Cache hit rate
        - Response time statistics (avg, p95, p99)
        - Stage timing breakdowns
        - Token savings and compression ratio
    """
    from datetime import timedelta
    from context_engine.di.container_manager import ContainerManager
    
    trace_id = request.state.trace_id
    logger.info(f"[{trace_id}] Metrics request for {hours} hour(s)")
    
    try:
        # Validate hours parameter
        if hours < 1:
            hours = 1
        elif hours > 24:
            hours = 24
        
        # Get container and metrics service
        container = ContainerManager.get_container()
        
        # Check if metrics are enabled
        if not hasattr(container, 'performance_metrics'):
            return JSONResponse(
                status_code=503,
                content={
                    "success": False,
                    "error": "Metrics collection is not enabled",
                    "trace_id": trace_id
                }
            )
        
        performance_metrics = container.performance_metrics()
        
        # Get metrics for time window
        time_window = timedelta(hours=hours)
        metrics = await performance_metrics.get_metrics(time_window)
        
        # Convert to dict for JSON response
        response_data = {
            "success": True,
            "time_window_hours": hours,
            "metrics": metrics.model_dump(),
            "trace_id": trace_id
        }
        
        return JSONResponse(content=response_data)
        
    except Exception as e:
        logger.error(f"[{trace_id}] Error retrieving metrics: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "Failed to retrieve metrics",
                "details": str(e),
                "trace_id": trace_id
            }
        )


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"service": "OmInsights MCP Client API", "version": "1.0.0"}