"""Error response models for centralized exception handling.

This module defines Pydantic models for structured error responses
used across all OmInsights APIs.
"""

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class ErrorContext(BaseModel):
    """Context information about where the error occurred.
    
    Provides debugging information including the processing stage,
    component name, code location, and additional details.
    """

    stage: Optional[str] = Field(default=None,
        description="Processing stage where error occurred (e.g., context_loading, tool_execution)")
    component: Optional[str] = Field(default=None,
        description="Component name where error originated (e.g., MCPClient, RedisStore)")
    location: Optional[str] = Field(default=None, description="Code location in format 'filename:function:line'")
    details: Optional[Dict[str, Any]] = Field(default_factory=dict,
        description="Additional error details as key-value pairs")


class ErrorResponse(BaseModel):
    """Standardized error response for all API endpoints.
    
    This model defines the structure of all error responses returned
    by OmInsights APIs, ensuring consistency across services.
    """

    success: bool = Field(default=False, description="Always false for error responses")
    error_code: str = Field(..., description="Unique error code (e.g., CE-VAL-001, OM-GEN-001)",
        pattern=r"^[A-Z]{2}-[A-Z]{3}-\d{3}$")
    message: str = Field(..., description="Human-readable error message")
    trace_id: str = Field(..., description="Request trace ID for correlation")
    timestamp: str = Field(..., description="ISO 8601 timestamp when error occurred")
    error_context: ErrorContext = Field(default_factory=ErrorContext,
        description="Context information about where the error occurred")
    stack_trace: Optional[str] = Field(default=None, description="Stack trace (included only in debug mode)")

    class Config:
        """Pydantic model configuration."""
        extra = "forbid"

    def to_dict(self, exclude_none: bool = True) -> Dict[str, Any]:
        """Convert model to dictionary for JSON serialization.
        
        Args:
            exclude_none: If True, exclude fields with None values
            
        Returns:
            Dictionary representation of the error response
        """
        return self.model_dump(exclude_none=exclude_none)

    @classmethod
    def create(cls, error_code: str, message: str, trace_id: str, stage: Optional[str] = None,
            component: Optional[str] = None, location: Optional[str] = None, details: Optional[Dict[str, Any]] = None,
            stack_trace: Optional[str] = None, timestamp: Optional[str] = None) -> "ErrorResponse":
        """Factory method to create an ErrorResponse with context.
        
        Args:
            error_code: Unique error code (format: XX-YYY-NNN)
            message: Human-readable error message
            trace_id: Request trace ID for correlation
            stage: Processing stage where error occurred
            component: Component name where error originated
            location: Code location (filename:function:line)
            details: Additional error details
            stack_trace: Stack trace (for debug mode)
            timestamp: ISO 8601 timestamp (defaults to current time)
            
        Returns:
            ErrorResponse instance
        """
        error_context = ErrorContext(stage=stage, component=component, location=location, details=details or {})

        return cls(success=False, error_code=error_code, message=message, trace_id=trace_id,
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(), error_context=error_context,
            stack_trace=stack_trace)
