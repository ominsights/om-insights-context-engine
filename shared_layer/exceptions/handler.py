"""Centralized exception handler for the OmInsights platform.

This module provides a centralized handler that processes all exceptions
and generates structured JSON responses with rich debugging context.

The handler integrates with StructuredLogger for consistent JSON logging
with automatic trace_id correlation from LogContext.
"""

import logging
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

from fastapi import Request
from fastapi.responses import JSONResponse

from shared_layer.exceptions.error_codes import ErrorCodeRegistry
from shared_layer.exceptions.models import ErrorContext, ErrorResponse
from shared_layer.logging.structured_logger import StructuredLogger
from shared_layer.logging.context import LogContext


class CentralizedExceptionHandler:
    """Centralized handler for all exceptions.
    
    This handler processes exceptions and generates structured JSON responses
    with consistent error codes, messages, and debugging context.
    
    Features:
    - Maps exceptions to appropriate HTTP status codes
    - Extracts error context (stage, component, location)
    - Filters sensitive data from error messages
    - Provides structured logging via StructuredLogger with trace_id correlation
    - Supports debug mode for stack trace inclusion
    
    Usage:
        handler = CentralizedExceptionHandler(debug_mode=False)
        
        try:
            # ... some operation
        except Exception as e:
            return handler.handle(e, request=request)
    """

    # Patterns that indicate sensitive data in error messages
    SENSITIVE_PATTERNS: List[str] = ["password", "secret", "key", "token", "credential", "api_key", "apikey", "auth",
        "bearer", ]

    # Generic message to use when sensitive data is detected
    FILTERED_MESSAGE = "An error occurred (details filtered for security)"

    def __init__(
        self,
        logger: Optional[Union[logging.Logger, StructuredLogger]] = None,
        debug_mode: bool = False
    ):
        """Initialize the exception handler.
        
        Args:
            logger: Logger instance for structured logging. If None, uses StructuredLogger.
                   Accepts both standard logging.Logger (for backward compatibility)
                   and StructuredLogger (recommended).
            debug_mode: If True, include stack traces in error responses.
        """
        # Use StructuredLogger by default for consistent JSON logging with trace_id
        if logger is None:
            self._structured_logger = StructuredLogger.get_logger()
            self.logger = None
        elif isinstance(logger, StructuredLogger):
            self._structured_logger = logger
            self.logger = None
        else:
            # Backward compatibility: accept standard Python logger
            self.logger = logger
            self._structured_logger = None
        
        self.debug_mode = debug_mode

    def handle(self, exception: Exception, request: Optional[Request] = None, trace_id: Optional[str] = None,
            debug: Optional[bool] = None) -> JSONResponse:
        """Handle an exception and return a structured JSON response.
        
        Args:
            exception: The exception to handle
            request: Optional FastAPI request for context extraction
            trace_id: Optional trace ID (extracted from request if not provided)
            debug: Override debug mode for this request (None uses instance default)
            
        Returns:
            JSONResponse with structured error information
        """
        # Determine trace_id
        resolved_trace_id = self._resolve_trace_id(trace_id, request)

        # Get error code and HTTP status from registry
        error_code = ErrorCodeRegistry.get_code(exception)
        http_status = ErrorCodeRegistry.get_http_status(exception)

        # Build error context from exception
        error_context = self._build_error_context(exception)

        # Get safe message (filtered for sensitive data)
        safe_message = self._get_safe_message(exception)

        # Determine if we should include stack trace
        include_stack_trace = debug if debug is not None else self.debug_mode
        stack_trace = self._get_stack_trace(exception) if include_stack_trace else None

        # Build the error response
        response = ErrorResponse(success=False, error_code=error_code, message=safe_message, trace_id=resolved_trace_id,
            timestamp=datetime.now(timezone.utc).isoformat(), error_context=error_context, stack_trace=stack_trace)

        # Log the exception with structured context
        self._log_exception(exception, response, request)

        return JSONResponse(status_code=http_status, content=response.to_dict(exclude_none=True))

    def _resolve_trace_id(self, trace_id: Optional[str], request: Optional[Request]) -> str:
        """Resolve the trace ID from provided value or request.
        
        Args:
            trace_id: Explicitly provided trace ID
            request: FastAPI request that may contain trace_id in state
            
        Returns:
            Resolved trace ID, or "unknown" if not available
        """
        if trace_id:
            return trace_id

        if request:
            # Try to get trace_id from request state
            state_trace_id = getattr(request.state, "trace_id", None)
            if state_trace_id:
                return state_trace_id

            # Try common header names for trace ID
            for header_name in ["X-Trace-ID", "X-Request-ID", "X-Correlation-ID"]:
                header_value = request.headers.get(header_name)
                if header_value:
                    return header_value

        return "unknown"

    def _build_error_context(self, exception: Exception) -> ErrorContext:
        """Extract context information from the exception.
        
        This method extracts stage, component, details, and location
        from exceptions that provide these attributes (e.g., OmInsightsException).
        
        Args:
            exception: The exception to extract context from
            
        Returns:
            ErrorContext with extracted information
        """
        context = ErrorContext()

        # Extract stage from exception if available
        if hasattr(exception, "stage") and exception.stage:
            context.stage = exception.stage

        # Extract component from exception if available
        if hasattr(exception, "component") and exception.component:
            context.component = exception.component

        # Extract details from exception if available
        if hasattr(exception, "details") and exception.details:
            context.details = exception.details

        # Get location - prefer exception's location, fallback to inference
        if hasattr(exception, "location") and exception.location and exception.location != "unknown":
            context.location = exception.location
        else:
            context.location = self._infer_location(exception)

        return context

    def _infer_location(self, exception: Exception) -> str:
        """Infer the code location from the exception traceback.
        
        This method extracts the location where the exception was raised
        from its traceback, formatted as "filename:function:line".
        
        Args:
            exception: The exception to extract location from
            
        Returns:
            Location string in format "filename:function:line", or "unknown"
        """
        try:
            tb = exception.__traceback__
            if tb is None:
                return "unknown"

            # Extract traceback frames
            tb_list = traceback.extract_tb(tb)
            if not tb_list:
                return "unknown"

            # Use the last frame (where exception was raised)
            last_frame = tb_list[-1]
            return f"{last_frame.filename}:{last_frame.name}:{last_frame.lineno}"
        except Exception:
            return "unknown"

    def _get_safe_message(self, exception: Exception) -> str:
        """Get a safe error message, filtering sensitive information.
        
        This method checks if the error message contains any sensitive
        patterns (passwords, secrets, tokens, etc.) and returns a generic
        message if sensitive data is detected.
        
        Args:
            exception: The exception to get message from
            
        Returns:
            Safe error message (filtered if sensitive data detected)
        """
        message = str(exception)

        # Check for sensitive patterns (case-insensitive)
        message_lower = message.lower()
        for pattern in self.SENSITIVE_PATTERNS:
            if pattern.lower() in message_lower:
                return self.FILTERED_MESSAGE

        return message

    def _get_stack_trace(self, exception: Exception) -> str:
        """Get formatted stack trace from exception.
        
        Args:
            exception: The exception to get stack trace from
            
        Returns:
            Formatted stack trace string
        """
        return "".join(traceback.format_exception(type(exception), exception, exception.__traceback__))

    def _log_exception(self, exception: Exception, response: ErrorResponse, request: Optional[Request]) -> None:
        """Log the exception with structured context.
        
        This method logs the exception with all relevant context information
        using StructuredLogger for consistent JSON output with automatic
        trace_id correlation from LogContext.
        
        Args:
            exception: The original exception
            response: The ErrorResponse being returned
            request: Optional FastAPI request for additional context
        """
        # Build structured log data
        log_data: Dict[str, Any] = {
            "error_code": response.error_code,
            "error_message": response.message,
        }

        # Add error context fields
        if response.error_context:
            if response.error_context.stage:
                log_data["stage"] = response.error_context.stage
            if response.error_context.component:
                log_data["component"] = response.error_context.component
            if response.error_context.location:
                log_data["error_location"] = response.error_context.location

        # Add request metadata if available
        if request:
            log_data["endpoint"] = str(request.url.path)
            log_data["method"] = request.method

            # Try to extract business_id and session_id from request body or state
            if hasattr(request.state, "business_id"):
                log_data["business_id"] = request.state.business_id
            if hasattr(request.state, "session_id"):
                log_data["session_id"] = request.state.session_id

        # Add service-specific info for external service errors
        if hasattr(exception, "service_name") and exception.service_name:
            log_data["service_name"] = exception.service_name
        if hasattr(exception, "operation") and exception.operation:
            log_data["operation"] = exception.operation

        # Log using StructuredLogger (preferred) or fallback to standard logger
        try:
            if self._structured_logger:
                # StructuredLogger automatically includes trace_id from LogContext
                self._structured_logger.error(
                    f"Exception handled: {response.error_code} - {response.message}",
                    exc_info=exception,
                    **log_data
                )
            elif self.logger:
                # Backward compatibility: use standard Python logger
                # Add trace_id manually since standard logger doesn't have LogContext integration
                log_data["trace_id"] = response.trace_id
                log_data["timestamp"] = response.timestamp
                self.logger.error(
                    f"Exception handled: {response.error_code} - {response.message}",
                    extra=log_data,
                    exc_info=exception
                )
        except Exception:
            # If logging fails, don't let it break the error handler
            # Fall back to basic logging
            try:
                if self._structured_logger:
                    self._structured_logger.error(
                        f"Exception handled: {response.error_code} - {response.message}"
                    )
                elif self.logger:
                    self.logger.error(
                        f"Exception handled: {response.error_code} - {response.message}"
                    )
            except Exception:
                pass  # Silently ignore if even basic logging fails
