"""FastAPI app factory for Context Engine."""

from fastapi import FastAPI

from context_engine.api.routes import include_context_engine_routes
from context_engine.bootstrap.error_handlers import register_error_handling
from context_engine.bootstrap.lifespan import context_engine_lifespan
from context_engine.bootstrap.middleware import register_middlewares


def create_app() -> FastAPI:
    """Build the FastAPI app and attach static application wiring."""
    app = FastAPI(
        title="OmInsights Context Engine",
        version="2.1.0",
        lifespan=context_engine_lifespan,
    )

    register_error_handling(app)
    register_middlewares(app)
    include_context_engine_routes(app)
    return app
