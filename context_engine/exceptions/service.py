"""Service layer exceptions."""

from typing import Any, Dict, Optional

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
    
    def __init__(
        self,
        message: str,
        tool_name: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        stage: Optional[str] = None,
        component: Optional[str] = None,
        cause: Optional[Exception] = None
    ):
        """Initialize MCP execution error.
        
        Args:
            message: Human-readable error message
            tool_name: Optional name of the tool that failed
            details: Optional dictionary containing additional error context
            stage: Processing stage where error occurred
            component: Component name where error originated
            cause: Original exception that caused this error
        """
        error_details = details.copy() if details else {}
        if tool_name:
            error_details["tool_name"] = tool_name
        super().__init__(
            message=message,
            details=error_details,
            stage=stage,
            component=component,
            cause=cause
        )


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
    
    def __init__(
        self,
        message: str,
        memory_type: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        stage: Optional[str] = None,
        component: Optional[str] = None,
        cause: Optional[Exception] = None
    ):
        """Initialize memory error.
        
        Args:
            message: Human-readable error message
            memory_type: Optional type of memory (e.g., 'session', 'business')
            details: Optional dictionary containing additional error context
            stage: Processing stage where error occurred
            component: Component name where error originated
            cause: Original exception that caused this error
        """
        error_details = details.copy() if details else {}
        if memory_type:
            error_details["memory_type"] = memory_type
        super().__init__(
            message=message,
            details=error_details,
            stage=stage,
            component=component,
            cause=cause
        )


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
    
    def __init__(
        self,
        message: str,
        prompt_component: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        stage: Optional[str] = None,
        component: Optional[str] = None,
        cause: Optional[Exception] = None
    ):
        """Initialize prompt building error.
        
        Args:
            message: Human-readable error message
            prompt_component: Optional component that failed (e.g., 'context_fusion', 'reranking')
            details: Optional dictionary containing additional error context
            stage: Processing stage where error occurred
            component: Component name where error originated
            cause: Original exception that caused this error
        """
        error_details = details.copy() if details else {}
        if prompt_component:
            error_details["prompt_component"] = prompt_component
        super().__init__(
            message=message,
            details=error_details,
            stage=stage,
            component=component,
            cause=cause
        )


class LLMInvocationError(ServiceError):
    """Exception raised when LLM invocation fails.
    
    This exception is raised when the language model call fails
    due to timeout, API errors, or invalid responses.
    
    Examples:
        - LLM API timeout
        - Rate limiting
        - Invalid response format
        - Model unavailable
    """
    pass


class ContextLoadingError(ServiceError):
    """Exception raised when context loading fails.
    
    This exception is raised when session or business context
    cannot be loaded from storage.
    
    Examples:
        - Redis connection failure
        - MongoDB query timeout
        - Invalid session data format
    """
    pass
