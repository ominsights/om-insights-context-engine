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

    # Initialize tiered cache (V2): preload embedding model + ensure vector index
    try:
        container = ContainerManager.get_container()
        cache_enabled = container.config.caching.semantic_cache.enabled()
        tier2_enabled = container.config.caching.semantic_cache.tier2_enabled()

        if cache_enabled:
            logger.info("Tiered cache enabled (Tier 1: exact match)")

            if tier2_enabled:
                # Preload embedding model to avoid first-request latency (~10s cold load)
                embedding_svc = container.embedding_service()
                embedding_svc.preload()
                logger.info("Embedding model preloaded for Tier 2")

                # Ensure Redis vector search index exists for Tier 2
                sem_cache = container.semantic_cache_v2()
                index_ok = await sem_cache.ensure_index()
                if index_ok:
                    logger.info("Tier 2 (semantic) vector index ready")
                else:
                    logger.warning("Tier 2 (semantic) index creation failed — Tier 2 disabled at runtime")
            else:
                logger.info("Tier 2 (semantic) disabled by feature flag — Tier 1 only")
        else:
            logger.info("Tiered cache disabled — skipping all cache setup")
    except Exception as e:
        # Non-fatal — cache is optional, pipeline works without it
        logger.warning(f"Tiered cache startup failed (non-fatal): {e}")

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
