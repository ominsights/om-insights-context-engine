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
    success: bool = Field(..., description="Request success flag")
    data: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Actual response payload")
    error: Optional[str] = Field(None, description="Error message if any")

    class Config:
        extra = "forbid"