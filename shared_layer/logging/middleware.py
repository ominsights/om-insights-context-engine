# shared_layer/logging/middleware.py
"""FastAPI middleware for automatic request logging and context setup.

This module provides LoggingMiddleware for automatic request context setup,
request entry/completion logging, and context cleanup.

Usage:
    from shared_layer.logging import LoggingMiddleware
    
    app = FastAPI()
    app.add_middleware(LoggingMiddleware)
"""

import time
from typing import Callable, Optional

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from shared_layer.logging.context import LogContext
from shared_layer.logging.structured_logger import StructuredLogger


class LoggingMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware for automatic request logging and context setup.
    
    Features:
    - Extracts trace_id from request.state (set by trace_id middleware)
    - Sets LogContext at request start with trace_id
    - Logs request entry with method and path
    - Logs request completion with status code and duration
    - Clears context after request to prevent leakage
    
    Usage:
        from shared_layer.logging import LoggingMiddleware
        
        app = FastAPI()
        app.add_middleware(LoggingMiddleware)
        
        # Or with custom service name
        app.add_middleware(LoggingMiddleware, service="my-service")
    
    Requirements: 7.1, 7.2, 7.3, 7.4, 7.5
    """
    
    def __init__(self, app: Callable, service: Optional[str] = None):
        """Initialize the middleware.
        
        Args:
            app: The FastAPI/Starlette application
            service: Optional service name for logging (default: from env)
        """
        super().__init__(app)
        self.logger = StructuredLogger.get_logger(service)
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process the request with logging and context management.
        
        Args:
            request: The incoming HTTP request
            call_next: The next middleware/handler in the chain
            
        Returns:
            The HTTP response
        """
        start_time = time.perf_counter()
        
        # Extract trace_id from request state (set by trace_id middleware)
        trace_id = getattr(request.state, "trace_id", None)
        
        # Set initial context with trace_id
        LogContext.set(trace_id=trace_id)
        
        # Build query params dict (only if present)
        query_params = dict(request.query_params) if request.query_params else None
        
        # Log request entry
        self.logger.info(
            "Request started",
            method=request.method,
            path=str(request.url.path),
            query_params=query_params
        )
        
        try:
            response = await call_next(request)
            
            # Log request completion
            duration_ms = (time.perf_counter() - start_time) * 1000
            self.logger.info(
                "Request completed",
                method=request.method,
                path=str(request.url.path),
                status_code=response.status_code,
                duration_ms=round(duration_ms, 2)
            )
            
            return response
            
        except Exception as e:
            # Log request failure
            duration_ms = (time.perf_counter() - start_time) * 1000
            self.logger.error(
                "Request failed",
                exc_info=e,
                method=request.method,
                path=str(request.url.path),
                duration_ms=round(duration_ms, 2)
            )
            raise
            
        finally:
            # Clear context to prevent leakage between requests
            LogContext.clear()


def setup_request_context(
    trace_id: Optional[str] = None,
    business_id: Optional[str] = None,
    session_id: Optional[str] = None
) -> None:
    """Helper to set request context from endpoint.
    
    Call this at the start of your endpoint to set business context
    that will be automatically included in all subsequent log entries.
    
    Args:
        trace_id: Unique identifier for request tracking
        business_id: Business/tenant identifier
        session_id: Session identifier
    
    Usage:
        @app.post("/v1/context-engine")
        async def handler(request: Request, body: RequestModel):
            setup_request_context(
                trace_id=request.state.trace_id,
                business_id=body.business_id,
                session_id=body.session_id
            )
            # All subsequent logs will include these values
            ...
    
    Requirements: 7.2
    """
    LogContext.set(
        trace_id=trace_id,
        business_id=business_id,
        session_id=session_id
    )
