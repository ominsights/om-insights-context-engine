# MCP Response
#
# The mcp_response.py file defines the final output structure, including the answer, debug information, and updated context.
#
# Key Responsibilities:
#   • Response Construction: Builds the final response, incorporating the answer, debug information, and updated context.
#   • Consistent Output: Ensures that the response is consistent and adheres to expected formats and standards.
#   • Debug Information: Provides detailed debug information to aid in troubleshooting and analysis.
#
# Future Enhancements:
#   • Enhanced Debugging Tools: Develop tools to provide more detailed and actionable debug information.
#   • Response Optimization: Implement techniques to optimize response construction and delivery.
#   • Customizable Response Formats: Allow for customizable response formats to meet specific needs and preferences.

# mcp_server/models/mcp_response.py

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any


class MCPResponse(BaseModel):
    """
    Response model for the Context Engine API.
    
    This model represents the standardized structure of responses returned by the Context Engine
    service. It provides a consistent interface for both successful responses and error conditions,
    ensuring clients can reliably parse and handle all response types.
    
    The response follows a success/data/error pattern where:
    - On success: success=True, data contains the response payload, error is None
    - On failure: success=False, data may be empty or contain partial results, error contains the error message
    
    The model enforces strict validation and forbids extra fields to maintain API contract integrity.
    
    Attributes:
        success: Boolean flag indicating whether the request was processed successfully
        data: Dictionary containing the actual response payload (answer, context, debug info, etc.)
        error: Optional error message describing what went wrong if success is False
    
    Example (Success):
        ```python
        response = MCPResponse(
            success=True,
            data={
                "answer": "Sales increased by 15% last quarter",
                "context": {...},
                "trace_id": "trace_123"
            },
            error=None
        )
        ```
    
    Example (Error):
        ```python
        response = MCPResponse(
            success=False,
            data={},
            error="Invalid session_id: session not found"
        )
        ```
    """
    success: bool = Field(
        ..., 
        description="Boolean flag indicating whether the request was processed successfully"
    )
    data: Optional[Dict[str, Any]] = Field(
        default_factory=dict, 
        description="Dictionary containing the actual response payload including answer, context, debug information, and trace metadata"
    )
    error: Optional[str] = Field(
        None, 
        description="Optional error message describing what went wrong if success is False. Contains human-readable error details for debugging and user feedback"
    )

    class Config:
        extra = "forbid"