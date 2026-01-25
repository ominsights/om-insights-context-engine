"""Configuration-related exceptions."""

from typing import Any, Dict, Optional

from .base import ContextEngineException


class ConfigurationError(ContextEngineException):
    """Exception raised when configuration is missing or invalid.
    
    This exception is raised during application startup or runtime when
    required configuration is missing, invalid, or cannot be loaded.
    
    HTTP Status Code: 500 Internal Server Error
    
    Examples:
        - Missing required environment variables
        - Invalid YAML configuration syntax
        - Missing required configuration keys (e.g., MongoDB URI)
        - Invalid configuration values (e.g., negative timeout)
    """
    
    def __init__(
        self,
        message: str,
        config_key: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        stage: Optional[str] = None,
        component: Optional[str] = None,
        cause: Optional[Exception] = None
    ):
        """Initialize configuration error.
        
        Args:
            message: Human-readable error message
            config_key: Optional configuration key that caused the error
            details: Optional dictionary containing additional error context
            stage: Processing stage where error occurred
            component: Component name where error originated
            cause: Original exception that caused this error
        """
        error_details = details.copy() if details else {}
        if config_key:
            error_details["config_key"] = config_key
        super().__init__(
            message=message,
            details=error_details,
            stage=stage,
            component=component,
            cause=cause
        )
