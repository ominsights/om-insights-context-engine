"""External service exceptions."""

from .base import ContextEngineException


class ExternalServiceError(ContextEngineException):
    """Base exception for external service errors.
    
    This exception is raised when communication with external services
    (AWS, MongoDB, Redis, etc.) fails.
    
    HTTP Status Code: 503 Service Unavailable
    
    Examples:
        - Service timeout
        - Connection refused
        - Authentication failure
        - Service temporarily unavailable
    """
    
    def __init__(self, message: str, service_name: str = None, details: dict = None):
        """Initialize external service error.
        
        Args:
            message: Human-readable error message
            service_name: Optional name of the external service
            details: Optional dictionary containing additional error context
        """
        error_details = details or {}
        if service_name:
            error_details["service_name"] = service_name
        super().__init__(message, error_details)


class MongoDBError(ExternalServiceError):
    """Exception raised when MongoDB operations fail.
    
    This exception is raised when MongoDB connection, query,
    or write operations encounter errors.
    
    Examples:
        - Connection timeout
        - Authentication failure
        - Query execution failure
        - Write operation failure
        - Database not found
    """
    
    def __init__(self, message: str, operation: str = None, details: dict = None):
        """Initialize MongoDB error.
        
        Args:
            message: Human-readable error message
            operation: Optional operation that failed (e.g., 'find', 'insert', 'update')
            details: Optional dictionary containing additional error context
        """
        error_details = details or {}
        if operation:
            error_details["operation"] = operation
        error_details["service_name"] = "MongoDB"
        super().__init__(message, service_name="MongoDB", details=error_details)


class RedisError(ExternalServiceError):
    """Exception raised when Redis operations fail.
    
    This exception is raised when Redis connection or operations
    encounter errors.
    
    Examples:
        - Connection timeout
        - Authentication failure
        - Key not found
        - Set/Get operation failure
        - Redis server unavailable
    """
    
    def __init__(self, message: str, operation: str = None, details: dict = None):
        """Initialize Redis error.
        
        Args:
            message: Human-readable error message
            operation: Optional operation that failed (e.g., 'get', 'set', 'delete')
            details: Optional dictionary containing additional error context
        """
        error_details = details or {}
        if operation:
            error_details["operation"] = operation
        error_details["service_name"] = "Redis"
        super().__init__(message, service_name="Redis", details=error_details)


class BedrockError(ExternalServiceError):
    """Exception raised when AWS Bedrock operations fail.
    
    This exception is raised when Bedrock LLM invocation or
    embedding generation encounters errors.
    
    Examples:
        - Model not found
        - Invocation timeout
        - Rate limit exceeded
        - Invalid model parameters
        - Authentication failure
    """
    
    def __init__(self, message: str, model_id: str = None, details: dict = None):
        """Initialize Bedrock error.
        
        Args:
            message: Human-readable error message
            model_id: Optional Bedrock model ID that failed
            details: Optional dictionary containing additional error context
        """
        error_details = details or {}
        if model_id:
            error_details["model_id"] = model_id
        error_details["service_name"] = "AWS Bedrock"
        super().__init__(message, service_name="AWS Bedrock", details=error_details)
