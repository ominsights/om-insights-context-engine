"""API handler decorator for centralized exception handling.

This module provides a reusable decorator for FastAPI endpoints that
automatically handles exceptions and returns structured error responses.
"""

import asyncio
import functools
import logging
from typing import Any, Callable, Optional, TypeVar

from fastapi import Request

from shared_layer.exceptions.handler import CentralizedExceptionHandler

# Type variable for generic function signatures
F = TypeVar("F", bound=Callable[..., Any])


def api_handler(debug: bool = False, handler: Optional[CentralizedExceptionHandler] = None) -> Callable[[F], F]:
    """Decorator for FastAPI endpoints that provides centralized exception handling.
    
    This decorator wraps FastAPI endpoint functions to automatically catch
    exceptions and return structured error responses using the
    CentralizedExceptionHandler.
    
    Features:
    - Catches all exceptions and converts them to structured ErrorResponse
    - Automatically extracts trace_id from request
    - Supports both sync and async endpoint functions
    - Preserves original function metadata (name, docstring, etc.)
    - Configurable debug mode for stack trace inclusion
    
    Args:
        debug: Enable debug mode (include stack traces in error responses).
               Defaults to False.
        handler: Optional custom CentralizedExceptionHandler instance.
                 If not provided, a default handler will be created.
                 
    Returns:
        Decorator function that wraps the endpoint.
        
    Usage:
        @app.post("/v1/context-engine")
        @api_handler(debug=False)
        async def my_endpoint(request: Request):
            # ... endpoint logic
            return {"success": True, "data": result}
            
        # With custom handler
        custom_handler = CentralizedExceptionHandler(logger, debug_mode=True)
        
        @app.get("/v1/data")
        @api_handler(handler=custom_handler)
        async def get_data(request: Request):
            # ... endpoint logic
            return {"success": True, "data": data}
    
    Note:
        The decorator automatically detects whether the wrapped function
        is async or sync and uses the appropriate wrapper.
    """

    def decorator(func: F) -> F:
        # Determine if the function is async
        is_async = asyncio.iscoroutinefunction(func)

        if is_async:
            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                """Async wrapper for async endpoint functions."""
                # Extract request from arguments
                request = _extract_request(args, kwargs)

                # Extract trace_id from request if available
                trace_id = _extract_trace_id(request)

                try:
                    # Call the original async function
                    return await func(*args, **kwargs)
                except Exception as e:
                    # Get the exception handler (provided or default)
                    exc_handler = handler or _get_default_handler()

                    # Handle the exception and return structured response
                    return exc_handler.handle(e, request=request, trace_id=trace_id, debug=debug)

            return async_wrapper  # type: ignore
        else:
            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                """Sync wrapper for sync endpoint functions."""
                # Extract request from arguments
                request = _extract_request(args, kwargs)

                # Extract trace_id from request if available
                trace_id = _extract_trace_id(request)

                try:
                    # Call the original sync function
                    return func(*args, **kwargs)
                except Exception as e:
                    # Get the exception handler (provided or default)
                    exc_handler = handler or _get_default_handler()

                    # Handle the exception and return structured response
                    return exc_handler.handle(e, request=request, trace_id=trace_id, debug=debug)

            return sync_wrapper  # type: ignore

    return decorator


def _extract_request(args: tuple, kwargs: dict) -> Optional[Request]:
    """Extract FastAPI Request from function arguments.
    
    This function searches through both positional and keyword arguments
    to find a FastAPI Request object.
    
    Args:
        args: Positional arguments passed to the endpoint function
        kwargs: Keyword arguments passed to the endpoint function
        
    Returns:
        FastAPI Request object if found, None otherwise
    """
    # Search positional arguments
    for arg in args:
        if isinstance(arg, Request):
            return arg

    # Search keyword arguments
    # Check common parameter names for request
    for key in ["request", "req"]:
        if key in kwargs and isinstance(kwargs[key], Request):
            return kwargs[key]

    # Search all kwargs values
    for value in kwargs.values():
        if isinstance(value, Request):
            return value

    return None


def _extract_trace_id(request: Optional[Request]) -> Optional[str]:
    """Extract trace_id from a FastAPI Request.
    
    This function attempts to extract the trace_id from the request
    in the following order:
    1. request.state.trace_id
    2. X-Trace-ID header
    3. X-Request-ID header
    4. X-Correlation-ID header
    
    Args:
        request: FastAPI Request object (may be None)
        
    Returns:
        Trace ID string if found, None otherwise
    """
    if request is None:
        return None

    # Try to get from request state first
    try:
        state_trace_id = getattr(request.state, "trace_id", None)
        if state_trace_id:
            return state_trace_id
    except Exception:
        pass

    # Try common header names
    try:
        for header_name in ["X-Trace-ID", "X-Request-ID", "X-Correlation-ID"]:
            header_value = request.headers.get(header_name)
            if header_value:
                return header_value
    except Exception:
        pass

    return None


# Module-level cache for the default handler
_default_handler: Optional[CentralizedExceptionHandler] = None


def _get_default_handler() -> CentralizedExceptionHandler:
    """Get or create the default exception handler.
    
    This function provides a default CentralizedExceptionHandler instance
    for use when no custom handler is provided to the decorator.
    
    The handler is cached at module level for efficiency, but can also
    attempt to retrieve a handler from a DI container if available.
    
    Returns:
        CentralizedExceptionHandler instance
    """
    global _default_handler

    # Try to get handler from DI container if available
    try:
        from shared_layer.core_container import CoreContainer

        # Check if container has an exception handler configured
        container = CoreContainer()
        if hasattr(container, "exception_handler"):
            handler = container.exception_handler()
            if handler is not None:
                return handler
    except Exception:
        # DI container not available or not configured
        pass

    # Use cached default handler or create new one
    if _default_handler is None:
        logger = logging.getLogger("shared_layer.exceptions")
        _default_handler = CentralizedExceptionHandler(logger=logger, debug_mode=False)

    return _default_handler


def set_default_handler(handler: CentralizedExceptionHandler) -> None:
    """Set the default exception handler for the decorator.
    
    This function allows configuring a custom default handler that will
    be used by all @api_handler decorators that don't specify their own
    handler.
    
    This is useful for:
    - Setting up a handler with custom logging configuration
    - Enabling debug mode globally
    - Integration with application-wide configuration
    
    Args:
        handler: CentralizedExceptionHandler instance to use as default
        
    Example:
        # At application startup
        from shared_layer.exceptions.decorator import set_default_handler
        
        custom_handler = CentralizedExceptionHandler(
            logger=my_logger,
            debug_mode=settings.DEBUG
        )
        set_default_handler(custom_handler)
    """
    global _default_handler
    _default_handler = handler


def reset_default_handler() -> None:
    """Reset the default exception handler to None.
    
    This function clears the cached default handler, causing a new
    one to be created on the next call to _get_default_handler().
    
    This is primarily useful for testing purposes.
    """
    global _default_handler
    _default_handler = None
