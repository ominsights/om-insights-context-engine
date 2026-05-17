"""FastAPI lifespan wiring for Context Engine runtime resources."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from context_engine.bootstrap.runtime_warmup import shutdown_runtime, startup_runtime


@asynccontextmanager
async def context_engine_lifespan(app: FastAPI):
    """Run startup and shutdown resource hooks for the FastAPI app."""
    del app
    await startup_runtime()
    try:
        yield
    finally:
        await shutdown_runtime()
