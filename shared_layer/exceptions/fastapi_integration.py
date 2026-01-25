"""FastAPI integration helpers for centralized exception handling.

This module provides helper functions to integrate the centralized exception
handling framework with FastAPI applications.
"""

import logging
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from shared_layer.exceptions.handler import CentralizedExceptionHandler


def register_exception_handlers(app: FastAPI, handler: Optional[CentralizedExceptionHandler] = None,
        debug_mode: bool = False, logger: Optional[logging.Logger] = None) -> CentralizedExceptionHandler:
    """Register centralized exception handlers with a FastAPI application.
    
    This function registers a single generic exception handler that catches
    all exceptions and returns structured error responses using the
    CentralizedExceptionHandler.
    
    Args:
        app: FastAPI application instance to register handlers with
        handler: Optional custom CentralizedExceptionHandler instance.
                 If not provided, a new handler will be created.
        debug_mode: Enable debug mode for stack trace inclusion.
                    Only used if handler is not provided.
        logger: Logger instance for the handler.
                Only used if handler is not provided.
                
    Returns:
        The CentralizedExceptionHandler instance being used
        
    Usage:
        from fastapi import FastAPI
        from shared_layer.exceptions import register_exception_handlers
        
        app = FastAPI()
        
        # Basic usage - creates default handler
        register_exception_handlers(app)
        
        # With debug mode
        register_exception_handlers(app, debug_mode=True)
        
        # With custom handler
        custom_handler = CentralizedExceptionHandler(my_logger, debug_mode=True)
        register_exception_handlers(app, handler=custom_handler)
        
        # With custom logger
        register_exception_handlers(app, logger=my_logger)
    """
    # Create handler if not provided
    if handler is None:
        handler = CentralizedExceptionHandler(logger=logger or logging.getLogger("shared_layer.exceptions"),
            debug_mode=debug_mode)

    # Register the generic exception handler
    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Handle all unhandled exceptions with structured error response."""
        return handler.handle(exc, request=request)

    return handler


def create_exception_handler(debug_mode: bool = False,
        logger: Optional[logging.Logger] = None) -> CentralizedExceptionHandler:
    """Create a CentralizedExceptionHandler with common defaults.
    
    This is a convenience function for creating a handler with sensible
    defaults for use in FastAPI applications.
    
    Args:
        debug_mode: Enable debug mode for stack trace inclusion
        logger: Logger instance. If not provided, creates a default logger.
        
    Returns:
        Configured CentralizedExceptionHandler instance
        
    Usage:
        from shared_layer.exceptions import create_exception_handler
        
        # Create handler with defaults
        handler = create_exception_handler()
        
        # Create handler with debug mode
        handler = create_exception_handler(debug_mode=True)
        
        # Use with register_exception_handlers
        handler = create_exception_handler(debug_mode=settings.DEBUG)
        register_exception_handlers(app, handler=handler)
    """
    return CentralizedExceptionHandler(logger=logger or logging.getLogger("shared_layer.exceptions"),
        debug_mode=debug_mode)
