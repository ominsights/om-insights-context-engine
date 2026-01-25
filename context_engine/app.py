import uuid

from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from context_engine.di.container_manager import ContainerManager
# Import Context Engine error registration
from context_engine.exceptions import register_context_engine_errors
from context_engine.handler import process_request
from context_engine.models.mcp_response import MCPResponse
from context_engine.models.request import Request
# Import centralized exception handling from shared_layer
from shared_layer.exceptions import register_exception_handlers, api_handler
# Import centralized logging framework
from shared_layer.logging import StructuredLogger, LoggingMiddleware

# Get structured logger for this module
logger = StructuredLogger.get_logger("context-engine")

app = FastAPI(title="OmInsights - MCP Client API", version="1.0.0", )


@app.on_event("startup")
async def startup_event():
    """
    Initialize the DI container and centralized exception handling at application startup.
    
    This ensures the container is created once and reused across all requests,
    maintaining proper singleton behavior for services.
    """
    logger.info("Initializing DI container")
    ContainerManager.initialize()
    logger.info("DI container initialized successfully")

    # Register Context Engine error codes with the shared registry
    logger.info("Registering Context Engine error codes")
    register_context_engine_errors()
    logger.info("Context Engine error codes registered successfully")

    # Register centralized exception handlers
    logger.info("Registering centralized exception handlers")
    register_exception_handlers(app, debug_mode=False, logger=None)
    logger.info("Centralized exception handlers registered successfully")
    
    logger.info("Context Engine startup complete")


# Optional CORS Setup
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"],
                   allow_headers=["*"], )


@app.middleware("http")
async def add_trace_id(request: FastAPIRequest, call_next):
    request.state.trace_id = str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Trace-Id"] = request.state.trace_id
    return response


# Add LoggingMiddleware after trace_id middleware for automatic request logging
# This middleware sets LogContext with trace_id and logs request entry/completion
app.add_middleware(LoggingMiddleware, service="context-engine")


# ==============================================================================
# LEGACY EXCEPTION HANDLERS (Commented for reference during migration)
# ==============================================================================
# These individual exception handlers have been replaced by the centralized
# exception handling framework in shared_layer.exceptions. The centralized
# handler provides:
# - Consistent error response structure (ErrorResponse model)
# - Automatic error code assignment via ErrorCodeRegistry
# - Rich debugging context (stage, component, location)
# - Sensitive data filtering
# - Structured logging
#
# To revert to legacy handlers, uncomment the handlers below and remove
# the register_exception_handlers() call in startup_event().
# ==============================================================================

# @app.exception_handler(ValidationError)
# async def validation_error_handler(request: FastAPIRequest, exc: ValidationError):
#     """Handle validation errors with 400 Bad Request."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] Validation error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=400,
#         content={
#             "success": False,
#             "error": exc.message,
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(ConfigurationError)
# async def configuration_error_handler(request: FastAPIRequest, exc: ConfigurationError):
#     """Handle configuration errors with 500 Internal Server Error."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] Configuration error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=500,
#         content={
#             "success": False,
#             "error": "Configuration error occurred",
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(MCPExecutionError)
# async def mcp_execution_error_handler(request: FastAPIRequest, exc: MCPExecutionError):
#     """Handle MCP execution errors with 500 Internal Server Error."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] MCP execution error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=500,
#         content={
#             "success": False,
#             "error": exc.message,
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(MemoryError)
# async def memory_error_handler(request: FastAPIRequest, exc: MemoryError):
#     """Handle memory errors with 500 Internal Server Error."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] Memory error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=500,
#         content={
#             "success": False,
#             "error": exc.message,
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(PromptBuildingError)
# async def prompt_building_error_handler(request: FastAPIRequest, exc: PromptBuildingError):
#     """Handle prompt building errors with 500 Internal Server Error."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] Prompt building error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=500,
#         content={
#             "success": False,
#             "error": exc.message,
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(ServiceError)
# async def service_error_handler(request: FastAPIRequest, exc: ServiceError):
#     """Handle generic service errors with 500 Internal Server Error."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] Service error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=500,
#         content={
#             "success": False,
#             "error": exc.message,
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(MongoDBError)
# async def mongodb_error_handler(request: FastAPIRequest, exc: MongoDBError):
#     """Handle MongoDB errors with 503 Service Unavailable."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] MongoDB error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=503,
#         content={
#             "success": False,
#             "error": "Database service unavailable",
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(RedisError)
# async def redis_error_handler(request: FastAPIRequest, exc: RedisError):
#     """Handle Redis errors with 503 Service Unavailable."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] Redis error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=503,
#         content={
#             "success": False,
#             "error": "Cache service unavailable",
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(BedrockError)
# async def bedrock_error_handler(request: FastAPIRequest, exc: BedrockError):
#     """Handle Bedrock errors with 503 Service Unavailable."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] Bedrock error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=503,
#         content={
#             "success": False,
#             "error": "LLM service unavailable",
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(ExternalServiceError)
# async def external_service_error_handler(request: FastAPIRequest, exc: ExternalServiceError):
#     """Handle generic external service errors with 503 Service Unavailable."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] External service error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=503,
#         content={
#             "success": False,
#             "error": "External service unavailable",
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(ContextEngineException)
# async def context_engine_exception_handler(request: FastAPIRequest, exc: ContextEngineException):
#     """Handle generic Context Engine exceptions with 500 Internal Server Error."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.error(f"[{trace_id}] Context Engine error: {exc.message}", extra={"details": exc.details})
#     
#     return JSONResponse(
#         status_code=500,
#         content={
#             "success": False,
#             "error": exc.message,
#             "details": exc.details,
#             "trace_id": trace_id,
#         },
#     )


# @app.exception_handler(Exception)
# async def generic_exception_handler(request: FastAPIRequest, exc: Exception):
#     """Handle unexpected exceptions with 500 Internal Server Error."""
#     trace_id = getattr(request.state, "trace_id", "unknown")
#     logger.exception(f"[{trace_id}] Unexpected error: {str(exc)}")
#     
#     return JSONResponse(
#         status_code=500,
#         content={
#             "success": False,
#             "error": "An unexpected error occurred",
#             "details": {},
#             "trace_id": trace_id,
#         },
#     )

# ==============================================================================
# END LEGACY EXCEPTION HANDLERS
# ==============================================================================


@app.post("/v1/context-engine", response_model=MCPResponse)
@api_handler(debug=False)
async def context_engine_handler(mcp_request: Request, request: FastAPIRequest):
    """
    API handler for OmInsights MCP Context Engine.
    
    Exceptions are handled by the @api_handler decorator which provides
    centralized exception handling with structured error responses.
    """
    trace_id = request.state.trace_id
    logger.info(f"[{trace_id}] Incoming request received")

    response = await process_request(mcp_request, trace_id)

    return MCPResponse(success=True, data=response)



@app.get("/v1/metrics")
@api_handler(debug=False)
async def get_metrics(request: FastAPIRequest, hours: int = 1):
    """
    Get performance metrics for the specified time window.
    
    Exceptions are handled by the @api_handler decorator which provides
    centralized exception handling with structured error responses.
    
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
    from context_engine.exceptions import ServiceError

    trace_id = request.state.trace_id
    logger.info(f"[{trace_id}] Metrics request for {hours} hour(s)")

    # Validate hours parameter
    if hours < 1:
        hours = 1
    elif hours > 24:
        hours = 24

    # Get container and metrics service
    container = ContainerManager.get_container()

    # Check if metrics are enabled
    if not hasattr(container, 'performance_metrics'):
        raise ServiceError(message="Metrics collection is not enabled", details={"trace_id": trace_id},
                           stage="metrics_retrieval", component="PerformanceMetrics")

    performance_metrics = container.performance_metrics()

    # Get metrics for time window
    time_window = timedelta(hours=hours)
    metrics = await performance_metrics.get_metrics(time_window)

    # Convert to dict for JSON response
    response_data = {"success": True, "time_window_hours": hours, "metrics": metrics.model_dump(), "trace_id": trace_id}

    return JSONResponse(content=response_data)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"service": "OmInsights MCP Client API", "version": "1.0.0"}
