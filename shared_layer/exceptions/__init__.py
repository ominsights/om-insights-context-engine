"""Centralized exception handling for the OmInsights platform.

This package provides a reusable exception handling framework for all
OmInsights APIs, including:

- OmInsightsException: Platform-wide base exception with context capture
- ErrorResponse, ErrorContext: Pydantic models for structured error responses
- ErrorCode, ErrorCodeRegistry: Error code definitions and registry
- CentralizedExceptionHandler: Handler that processes exceptions into structured responses
- api_handler: Decorator for FastAPI endpoints with automatic exception handling
- register_exception_handlers: FastAPI integration helper for registering handlers
- create_exception_handler: Factory function for creating handlers
"""

from shared_layer.exceptions.base import OmInsightsException
from shared_layer.exceptions.decorator import (
    api_handler,
    reset_default_handler,
    set_default_handler,
)
from shared_layer.exceptions.error_codes import ErrorCode, ErrorCodeRegistry
from shared_layer.exceptions.fastapi_integration import (
    create_exception_handler,
    register_exception_handlers,
)
from shared_layer.exceptions.handler import CentralizedExceptionHandler
from shared_layer.exceptions.models import ErrorContext, ErrorResponse

__all__ = [
    # Base exception
    "OmInsightsException",
    # Error codes
    "ErrorCode",
    "ErrorCodeRegistry",
    # Models
    "ErrorContext",
    "ErrorResponse",
    # Handler
    "CentralizedExceptionHandler",
    # Decorator
    "api_handler",
    "set_default_handler",
    "reset_default_handler",
    # FastAPI integration
    "register_exception_handlers",
    "create_exception_handler",
]
