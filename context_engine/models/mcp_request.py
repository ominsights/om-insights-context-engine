# MCP Request
#
# The mcp_request.py file represents the structure of the requests received by the API.
#
# Key Responsibilities:
#   • Request Validation: Ensures that incoming requests are properly formatted and adhere to expected structures.
#   • Data Integrity: Maintains the integrity of request data, preventing errors and inconsistencies.
#   • Standardized Input: Provides a standardized format for requests, facilitating consistent processing and handling.
#
# Future Enhancements:
#   • Advanced Validation Techniques: Implement more advanced validation techniques to enhance data integrity and security.
#   • Request Logging: Develop logging mechanisms to track and analyze request patterns and trends.
#   • Customizable Request Formats: Allow for customizable request formats to accommodate different use cases and requirements.

# mcp_server/models/mcp_request.py

from typing import Optional, Dict, Literal, Any
from pydantic import BaseModel, Field, constr, field_validator
from datetime import date

class DateRange(BaseModel):
    from_: date = Field(..., alias="from")
    to: date

class MCPRequest(BaseModel):
    request_id: constr(strip_whitespace=True, min_length=3, max_length=100)
    business_id: constr(strip_whitespace=True, min_length=3, max_length=100)
    user_id: Optional[constr(strip_whitespace=True, max_length=100)] = None
    session_id: Optional[constr(strip_whitespace=True, max_length=100)] = None
    conversation_id: Optional[constr(strip_whitespace=True, max_length=100)] = None
    query: constr(strip_whitespace=True, min_length=3)
    region: Optional[constr(strip_whitespace=True, max_length=100)] = None
    data_type: Optional[Literal["general","sales", "inventory", "marketing", "customer", "finance"]] = None
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
    filters: Optional[Dict[str, Any]] = Field(default_factory=dict)
    preferences: Optional[Dict[str, Any]] = Field(default_factory=dict)
    response_mode: Optional[Literal["auto", "summary", "tabular", "chart", "raw_json"]] = "auto"
    debug: Optional[bool] = False

    @field_validator("filters", mode="before")
    def validate_filters(cls, v):
        if "date_range" in v:
            DateRange(**v["date_range"])  # Validate date range format
        return v