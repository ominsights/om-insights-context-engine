"""Validation-related exceptions."""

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
    
    def __init__(self, message: str, field: str = None, details: dict = None):
        """Initialize validation error.
        
        Args:
            message: Human-readable error message
            field: Optional field name that failed validation
            details: Optional dictionary containing additional error context
        """
        error_details = details or {}
        if field:
            error_details["field"] = field
        super().__init__(message, error_details)
