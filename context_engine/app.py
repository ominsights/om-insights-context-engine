# context_engine/app.py
"""
FastAPI application for Context Engine.
"""

import uuid

from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.middleware.cors import CORSMiddleware

from context_engine.api.routers import query_router, health_router
from context_engine.di.container_manager import ContainerManager
from context_engine.exceptions import register_context_engine_errors
from shared_layer.exceptions import register_exception_handlers
from shared_layer.logging import StructuredLogger, LoggingMiddleware, DevLoggingMiddleware

logger = StructuredLogger.get_logger("context-engine")

app = FastAPI(title="OmInsights Context Engine", version="2.1.0", )


@app.on_event("startup")
async def startup_event():
    """Initialize DI container, exception handling, and persistent connections."""
    logger.info("Initializing DI container")
    ContainerManager.initialize()

    logger.info("Registering error codes")
    register_context_engine_errors()

    logger.info("Registering exception handlers")
    register_exception_handlers(app, debug_mode=False, logger=None)

    # Open persistent MCP transport connection (reused across all requests)
    try:
        container = ContainerManager.get_container()
        transport = container.mcp.transport()
        await transport.connect()
        logger.info("MCP transport persistent connection established")
    except Exception as e:
        # Non-fatal — transport will auto-connect on first request
        logger.warning(f"MCP transport startup connection failed (will retry on first request): {e}")

    logger.info("Context Engine startup complete")


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up persistent connections."""
    try:
        if ContainerManager.is_initialized():
            container = ContainerManager.get_container()
            transport = container.mcp.transport()
            await transport.disconnect()
            logger.info("MCP transport disconnected on shutdown")
    except Exception as e:
        logger.warning(f"MCP transport shutdown error (non-fatal): {e}")


# CORS
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"],
    allow_headers=["*"], )


@app.middleware("http")
async def add_trace_id(request: FastAPIRequest, call_next):
    """Add trace ID to every request."""
    request.state.trace_id = str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Trace-Id"] = request.state.trace_id
    return response


# Logging middleware
app.add_middleware(LoggingMiddleware, service="context-engine")

# Dev request/response logging (local only — logs full bodies)
import os as _os
if _os.getenv("ENVIRONMENT", "local") != "production":
    app.add_middleware(DevLoggingMiddleware, service_name="context-engine")

# Include routers
app.include_router(query_router)
app.include_router(health_router)


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "context_engine.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
