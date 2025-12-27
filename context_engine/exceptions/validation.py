"""Validation-related exceptions."""

from typing import Any, Dict, Optional

from .base import ContextEngineException


class ValidationError(ContextEngineException):
    """Exception raised when request validation fails.
    
    This exception is raised when incoming request data does not meet
    the required schema or business validation rules.
    
    HTTP Status Code: 400 Bad Request
    
    Examples:
        - Missing required fields in request
        - Invalid data types
        - Business rule violations (e.g., invalid session ID format)
    """
    
    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        stage: Optional[str] = None,
        component: Optional[str] = None,
        cause: Optional[Exception] = None
    ):
        """Initialize validation error.
        
        Args:
            message: Human-readable error message
            field: Optional field name that failed validation
            details: Optional dictionary containing additional error context
            stage: Processing stage where error occurred
            component: Component name where error originated
            cause: Original exception that caused this error
        """
        error_details = details.copy() if details else {}
        if field:
            error_details["field"] = field
        super().__init__(
            message=message,
            details=error_details,
            stage=stage,
            component=component,
            cause=cause
        )
