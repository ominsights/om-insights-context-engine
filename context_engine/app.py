from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uuid
import logging

from context_engine.handler import process_request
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
def context_engine_handler(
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

    response = process_request(mcp_request, trace_id)

    return MCPResponse(success=True, data=response)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"service": "OmInsights MCP Client API", "version": "1.0.0"}