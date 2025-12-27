"""Error code registry for centralized exception handling.

This module defines error codes and a registry for mapping exception types
to unique error codes across all OmInsights APIs.

Naming Convention: XX-YYY-NNN
- XX: Service prefix (OM=shared/generic, CE=Context Engine, FP=File Processor)
- YYY: Category (VAL=validation, CFG=config, SVC=service, EXT=external, GEN=generic)
- NNN: Sequence number (001-999)

Examples:
- OM-VAL-001: Generic validation error (shared)
- CE-VAL-001: Context Engine validation error
- FP-EXT-002: File Processor external service error
"""

from enum import Enum
from typing import Dict, Tuple, Type


class ErrorCode(str, Enum):
    """Base error codes for the OmInsights platform.
    
    These are generic/shared error codes that can be used across all services.
    Service-specific error codes should be registered at runtime using
    the ErrorCodeRegistry.
    
    Naming convention: XX-YYY-NNN
    - XX: Service prefix (OM=shared/generic)
    - YYY: Category (VAL=validation, CFG=config, SVC=service, EXT=external, GEN=generic)
    - NNN: Sequence number
    """

    # Generic/Shared Errors (OM-xxx-xxx)
    # Validation errors - client-side issues
    VALIDATION_ERROR = "OM-VAL-001"
    INVALID_REQUEST = "OM-VAL-002"
    MISSING_FIELD = "OM-VAL-003"
    INVALID_FORMAT = "OM-VAL-004"

    # Configuration errors - server-side config issues
    CONFIGURATION_ERROR = "OM-CFG-001"
    MISSING_CONFIG = "OM-CFG-002"
    INVALID_CONFIG = "OM-CFG-003"

    # Service errors - internal processing failures
    SERVICE_ERROR = "OM-SVC-001"
    PROCESSING_ERROR = "OM-SVC-002"
    INTERNAL_ERROR = "OM-SVC-003"

    # External service errors - third-party/infrastructure failures
    EXTERNAL_SERVICE_ERROR = "OM-EXT-001"
    CONNECTION_ERROR = "OM-EXT-002"
    TIMEOUT_ERROR = "OM-EXT-003"
    AUTHENTICATION_ERROR = "OM-EXT-004"

    # Generic/Unknown errors
    UNKNOWN_ERROR = "OM-GEN-001"
    UNEXPECTED_ERROR = "OM-GEN-002"


class ErrorCodeRegistry:
    """Registry mapping exception types to error codes.
    
    This registry provides a centralized way to map exception types to
    unique error codes and HTTP status codes. It supports runtime registration
    from multiple services, allowing each service to define its own error codes.
    
    The registry uses inheritance hierarchy lookup, meaning if a specific
    exception type is not registered, it will check parent classes.
    
    Usage:
        # Register a single exception
        ErrorCodeRegistry.register(ValidationError, "CE-VAL-001", 400)
        
        # Register multiple exceptions at once
        ErrorCodeRegistry.register_batch({
            ValidationError: ("CE-VAL-001", 400),
            ServiceError: ("CE-SVC-001", 500),
        })
        
        # Get error code for an exception
        code = ErrorCodeRegistry.get_code(my_exception)
        status = ErrorCodeRegistry.get_http_status(my_exception)
    """

    _registry: Dict[Type[Exception], str] = {}
    _http_status_map: Dict[Type[Exception], int] = {}
    _default_code: str = ErrorCode.UNKNOWN_ERROR.value
    _default_http_status: int = 500

    @classmethod
    def register(cls, exception_type: Type[Exception], error_code: str, http_status: int = 500) -> None:
        """Register an exception type with an error code and HTTP status.
        
        Args:
            exception_type: The exception class to register
            error_code: Unique error code (format: XX-YYY-NNN)
            http_status: HTTP status code to return (default: 500)
            
        Example:
            ErrorCodeRegistry.register(ValidationError, "CE-VAL-001", 400)
        """
        cls._registry[exception_type] = error_code
        cls._http_status_map[exception_type] = http_status

    @classmethod
    def register_batch(cls, mappings: Dict[Type[Exception], Tuple[str, int]]) -> None:
        """Register multiple exception types at once.
        
        Args:
            mappings: Dictionary mapping exception types to (error_code, http_status) tuples
            
        Example:
            ErrorCodeRegistry.register_batch({
                ValidationError: ("CE-VAL-001", 400),
                ServiceError: ("CE-SVC-001", 500),
            })
        """
        for exc_type, (code, status) in mappings.items():
            cls.register(exc_type, code, status)

    @classmethod
    def get_code(cls, exception: Exception) -> str:
        """Get error code for an exception, checking inheritance hierarchy.
        
        This method walks up the exception's class hierarchy (MRO) to find
        a registered error code. If no match is found, returns the default code.
        
        Args:
            exception: The exception instance to look up
            
        Returns:
            The registered error code, or default code if not found
            
        Example:
            try:
                raise ValidationError("Invalid input")
            except Exception as e:
                code = ErrorCodeRegistry.get_code(e)  # Returns "CE-VAL-001"
        """
        for exc_type in type(exception).__mro__:
            if exc_type in cls._registry:
                return cls._registry[exc_type]
        return cls._default_code

    @classmethod
    def get_http_status(cls, exception: Exception) -> int:
        """Get HTTP status code for an exception type.
        
        This method walks up the exception's class hierarchy (MRO) to find
        a registered HTTP status. If no match is found, returns 500.
        
        Args:
            exception: The exception instance to look up
            
        Returns:
            The registered HTTP status code, or 500 if not found
            
        Example:
            try:
                raise ValidationError("Invalid input")
            except Exception as e:
                status = ErrorCodeRegistry.get_http_status(e)  # Returns 400
        """
        for exc_type in type(exception).__mro__:
            if exc_type in cls._http_status_map:
                return cls._http_status_map[exc_type]
        return cls._default_http_status

    @classmethod
    def set_default_code(cls, code: str) -> None:
        """Set the default error code for unregistered exceptions.
        
        Args:
            code: The error code to use as default
            
        Example:
            ErrorCodeRegistry.set_default_code("CE-GEN-001")
        """
        cls._default_code = code

    @classmethod
    def set_default_http_status(cls, status: int) -> None:
        """Set the default HTTP status for unregistered exceptions.
        
        Args:
            status: The HTTP status code to use as default
            
        Example:
            ErrorCodeRegistry.set_default_http_status(500)
        """
        cls._default_http_status = status

    @classmethod
    def is_registered(cls, exception_type: Type[Exception]) -> bool:
        """Check if an exception type is registered.
        
        Args:
            exception_type: The exception class to check
            
        Returns:
            True if the exception type is registered, False otherwise
        """
        return exception_type in cls._registry

    @classmethod
    def get_all_codes(cls) -> Dict[Type[Exception], str]:
        """Get all registered error codes.
        
        Returns:
            Dictionary mapping exception types to error codes
        """
        return cls._registry.copy()

    @classmethod
    def clear(cls) -> None:
        """Clear all registered error codes.
        
        This is primarily useful for testing to reset the registry state.
        """
        cls._registry.clear()
        cls._http_status_map.clear()
        cls._default_code = ErrorCode.UNKNOWN_ERROR.value
        cls._default_http_status = 500
