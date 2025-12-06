"""Service layer exceptions."""

from .base import ContextEngineException


class ServiceError(ContextEngineException):
    """Base exception for service layer errors.
    
    This exception is raised when business logic operations fail
    within the service layer.
    
    HTTP Status Code: 500 Internal Server Error
    
    Examples:
        - Unexpected errors during request processing
        - Business logic failures
        - Internal state inconsistencies
    """
    pass


class MCPExecutionError(ServiceError):
    """Exception raised when MCP tool execution fails.
    
    This exception is raised when MCP tool loading, selection,
    or execution encounters an error.
    
    Examples:
        - Tool not found
        - Tool execution timeout
        - Tool returned invalid response
        - Tool selection failed
    """
    
    def __init__(self, message: str, tool_name: str = None, details: dict = None):
        """Initialize MCP execution error.
        
        Args:
            message: Human-readable error message
            tool_name: Optional name of the tool that failed
            details: Optional dictionary containing additional error context
        """
        error_details = details or {}
        if tool_name:
            error_details["tool_name"] = tool_name
        super().__init__(message, error_details)


class MemoryError(ServiceError):
    """Exception raised when memory operations fail.
    
    This exception is raised when session memory or business memory
    operations encounter errors.
    
    Examples:
        - Failed to load session memory
        - Failed to persist conversation history
        - Failed to retrieve business summaries
        - Memory store unavailable
    """
    
    def __init__(self, message: str, memory_type: str = None, details: dict = None):
        """Initialize memory error.
        
        Args:
            message: Human-readable error message
            memory_type: Optional type of memory (e.g., 'session', 'business')
            details: Optional dictionary containing additional error context
        """
        error_details = details or {}
        if memory_type:
            error_details["memory_type"] = memory_type
        super().__init__(message, error_details)


class PromptBuildingError(ServiceError):
    """Exception raised when prompt building fails.
    
    This exception is raised when the prompt builder cannot construct
    a valid prompt for the LLM.
    
    Examples:
        - Failed to synthesize context
        - Invalid tool results format
        - Missing required prompt components
        - Prompt exceeds token limit
    """
    
    def __init__(self, message: str, component: str = None, details: dict = None):
        """Initialize prompt building error.
        
        Args:
            message: Human-readable error message
            component: Optional component that failed (e.g., 'context_fusion', 'reranking')
            details: Optional dictionary containing additional error context
        """
        error_details = details or {}
        if component:
            error_details["component"] = component
        super().__init__(message, error_details)
