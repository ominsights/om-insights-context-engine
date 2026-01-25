"""Base exception class for the OmInsights platform.

This module defines the platform-wide base exception class that provides
context capture capabilities for consistent error handling across all
OmInsights APIs.
"""

import traceback
from typing import Any, Dict, Optional


class OmInsightsException(Exception):
    """Platform-wide base exception with context capture.
    
    All service-specific exceptions should inherit from this class
    to enable consistent error handling across the platform.
    
    This exception automatically captures the code location where it was raised
    and supports optional stage and component information for debugging.
    
    Attributes:
        message: Human-readable error message
        details: Optional dictionary containing additional error context
        stage: Processing stage where error occurred (e.g., context_loading)
        component: Component name where error originated (e.g., MCPClient)
        cause: Original exception that caused this error
        location: Code location where exception was raised (filename:function:line)
    
    Example:
        # Basic usage
        raise OmInsightsException("Something went wrong")
        
        # With context
        raise OmInsightsException(
            message="Failed to process request",
            stage="tool_execution",
            component="MCPClient",
            details={"tool_name": "get_data"}
        )
        
        # Using factory method
        raise OmInsightsException.from_context(
            "Operation failed",
            stage="validation",
            user_id="123"
        )
    """

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None, stage: Optional[str] = None,
            component: Optional[str] = None, cause: Optional[Exception] = None):
        """Initialize the exception with context information.
        
        Args:
            message: Human-readable error message
            details: Optional dictionary containing additional error context
            stage: Processing stage where error occurred (e.g., context_loading, tool_execution)
            component: Component name where error originated (e.g., MCPClient, RedisStore)
            cause: Original exception that caused this error (for exception chaining)
        """
        self.message = message
        self.details = details or {}
        self.stage = stage
        self.component = component
        self.cause = cause
        self.location: str = "unknown"

        # Capture the code location where exception was raised
        self._capture_location()

        # Initialize the base Exception class
        super().__init__(self.message)

        # Set the __cause__ for proper exception chaining
        if cause is not None:
            self.__cause__ = cause

    def _capture_location(self) -> None:
        """Capture the code location where exception was raised.
        
        This method walks up the call stack to find the first frame
        that is not within the exceptions module, which represents
        the actual location where the exception was raised.
        
        The location is stored in the format: "filename:function:line"
        """
        try:
            # Get the current call stack
            stack = traceback.extract_stack()

            # Walk backwards through the stack to find the first frame
            # that is not in an exceptions module
            for frame in reversed(stack[:-1]):  # Exclude the current frame
                # Skip frames that are within exception handling code
                if "exceptions" not in frame.filename.lower():
                    self.location = f"{frame.filename}:{frame.name}:{frame.lineno}"
                    return

            # If all frames are in exceptions modules, use the last non-current frame
            if len(stack) > 1:
                frame = stack[-2]
                self.location = f"{frame.filename}:{frame.name}:{frame.lineno}"
        except Exception:
            # If anything goes wrong, keep the default "unknown" location
            pass

    @classmethod
    def from_context(cls, message: str, **kwargs: Any) -> "OmInsightsException":
        """Factory method to create exception with automatic context capture.
        
        This method provides a convenient way to create exceptions with
        additional context. Any keyword arguments not recognized as standard
        parameters (stage, component, cause) are added to the details dict.
        
        Args:
            message: Human-readable error message
            **kwargs: Additional context. Recognized keys:
                - stage: Processing stage where error occurred
                - component: Component name where error originated
                - cause: Original exception that caused this error
                - Any other keys are added to the details dictionary
                
        Returns:
            OmInsightsException instance with captured context
            
        Example:
            # Create with stage and additional details
            exc = OmInsightsException.from_context(
                "Failed to execute tool",
                stage="tool_execution",
                component="MCPClient",
                tool_name="get_data",
                timeout=30
            )
            # exc.details == {"tool_name": "get_data", "timeout": 30}
        """
        # Extract known parameters
        stage = kwargs.pop("stage", None)
        component = kwargs.pop("component", None)
        cause = kwargs.pop("cause", None)

        # Remaining kwargs become details
        details = kwargs if kwargs else None

        return cls(message=message, details=details, stage=stage, component=component, cause=cause)

    def __str__(self) -> str:
        """Return string representation of the exception.
        
        Returns:
            String with message and details if present
        """
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message

    def __repr__(self) -> str:
        """Return detailed representation of the exception.
        
        Returns:
            String with class name and all attributes
        """
        return (f"{self.__class__.__name__}("
                f"message={self.message!r}, "
                f"stage={self.stage!r}, "
                f"component={self.component!r}, "
                f"location={self.location!r})")

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for serialization.
        
        Returns:
            Dictionary containing all exception attributes
        """
        return {"message": self.message, "details": self.details, "stage": self.stage, "component": self.component,
            "location": self.location, "cause": str(self.cause) if self.cause else None}
