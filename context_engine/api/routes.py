"""FastAPI route registration for Context Engine."""

from fastapi import FastAPI

from context_engine.api.routers import health_router, query_router, structured_extraction_router


def include_context_engine_routes(app: FastAPI) -> None:
    """Attach Context Engine HTTP routes to the FastAPI app."""
    app.include_router(query_router)
    app.include_router(structured_extraction_router)
    app.include_router(health_router)
