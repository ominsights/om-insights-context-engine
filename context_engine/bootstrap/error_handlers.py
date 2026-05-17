"""Application error-handler registration for Context Engine."""

from fastapi import FastAPI

from context_engine.exceptions import register_context_engine_error_codes
from shared_layer.exceptions import register_exception_handlers


def register_error_handling(app: FastAPI) -> None:
    """Register CE error codes and shared FastAPI exception handlers."""
    register_context_engine_error_codes()
    register_exception_handlers(app, debug_mode=False, logger=None)
