"""Context Engine error code registration.

This module registers Context Engine-specific error codes with the shared
ErrorCodeRegistry. It should be called during application startup to ensure
all Context Engine exceptions are properly mapped to error codes and HTTP statuses.

Error Code Naming Convention: CE-YYY-NNN
- CE: Context Engine service prefix
- YYY: Category (VAL=validation, CFG=config, SVC=service, EXT=external, GEN=generic)
- NNN: Sequence number (001-999)

Usage:
    from context_engine.exceptions.registration import register_context_engine_errors
    
    # Call during application startup
    register_context_engine_errors()
"""

from typing import Dict, Tuple, Type

from shared_layer.exceptions import ErrorCodeRegistry

from context_engine.exceptions.base import ContextEngineException
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.exceptions.external import (
    BedrockError,
    ExternalServiceError,
    MongoDBError,
    RedisError,
)
from context_engine.exceptions.service import (
    MCPExecutionError,
    MemoryError,
    PromptBuildingError,
    ServiceError,
)
from context_engine.exceptions.validation import ValidationError


# Context Engine specific error codes
# Format: ExceptionType: (error_code, http_status)
CE_ERROR_CODES: Dict[Type[Exception], Tuple[str, int]] = {
    # Base Context Engine exception
    ContextEngineException: ("CE-GEN-001", 500),
    
    # Validation errors - HTTP 400 Bad Request
    ValidationError: ("CE-VAL-001", 400),
    
    # Configuration errors - HTTP 500 Internal Server Error
    ConfigurationError: ("CE-CFG-001", 500),
    
    # Service layer errors - HTTP 500 Internal Server Error
    ServiceError: ("CE-SVC-001", 500),
    MCPExecutionError: ("CE-SVC-002", 500),
    MemoryError: ("CE-SVC-003", 500),
    PromptBuildingError: ("CE-SVC-004", 500),
    
    # External service errors - HTTP 503 Service Unavailable
    ExternalServiceError: ("CE-EXT-001", 503),
    MongoDBError: ("CE-EXT-002", 503),
    RedisError: ("CE-EXT-003", 503),
    BedrockError: ("CE-EXT-004", 503),
}


def register_context_engine_errors() -> None:
    """Register Context Engine error codes with the shared registry.
    
    This function should be called during application startup to ensure
    all Context Engine exceptions are properly mapped to error codes
    and HTTP status codes.
    
    The registration uses the shared ErrorCodeRegistry, which supports
    inheritance hierarchy lookup. This means if a specific exception
    subclass is not registered, the registry will fall back to the
    parent class's error code.
    
    Example:
        # In app.py or startup code
        from context_engine.exceptions.registration import register_context_engine_errors
        
        @app.on_event("startup")
        async def startup():
            register_context_engine_errors()
    """
    ErrorCodeRegistry.register_batch(CE_ERROR_CODES)


def get_context_engine_error_codes() -> Dict[Type[Exception], Tuple[str, int]]:
    """Get all Context Engine error codes.
    
    Returns:
        Dictionary mapping exception types to (error_code, http_status) tuples
        
    This is useful for documentation, testing, or introspection purposes.
    """
    return CE_ERROR_CODES.copy()
