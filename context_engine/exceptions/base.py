"""Base exception class for Context Engine.

This module defines the base exception class for the Context Engine,
which inherits from the shared OmInsightsException to enable consistent
error handling across the platform.
"""

from typing import Any, Dict, Optional

from shared_layer.exceptions import OmInsightsException


class ContextEngineException(OmInsightsException):
    """Base exception for all Context Engine errors.
    
    Inherits context capture from OmInsightsException.
    All Context Engine exceptions should inherit from this class.
    
    This class maintains backward compatibility with the original signature
    (message, details) while also supporting the new parameters from
    OmInsightsException (stage, component, cause).
    
    Attributes:
        message: Human-readable error message
        details: Optional dictionary containing additional error context
        stage: Processing stage where error occurred (inherited from OmInsightsException)
        component: Component name where error originated (inherited from OmInsightsException)
        cause: Original exception that caused this error (inherited from OmInsightsException)
        location: Code location where exception was raised (inherited from OmInsightsException)
    
    Example:
        # Backward compatible usage (original signature)
        raise ContextEngineException("Something went wrong")
        raise ContextEngineException("Error", {"key": "value"})
        
        # New usage with context
        raise ContextEngineException(
            message="Failed to process request",
            stage="tool_execution",
            component="MCPClient",
            details={"tool_name": "get_data"}
        )
    """
    
    def __init__(
        self,
        message: str,
        details: Optional[Dict[str, Any]] = None,
        stage: Optional[str] = None,
        component: Optional[str] = None,
        cause: Optional[Exception] = None
    ):
        """Initialize the exception.
        
        Args:
            message: Human-readable error message
            details: Optional dictionary containing additional error context
            stage: Processing stage where error occurred (e.g., context_loading, tool_execution)
            component: Component name where error originated (e.g., MCPClient, RedisStore)
            cause: Original exception that caused this error (for exception chaining)
        """
        super().__init__(
            message=message,
            details=details,
            stage=stage,
            component=component,
            cause=cause
        )
