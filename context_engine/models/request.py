# MCP Request
#
# The request.py file represents the structure of the requests received by the API.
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

# mcp_server/models/request.py

from typing import Optional, Dict, Literal, Any
from pydantic import BaseModel, Field, constr, field_validator
from datetime import date

class DateRange(BaseModel):
    """
    Date range filter for time-based queries.
    
    Used to specify temporal boundaries for data retrieval operations.
    
    Attributes:
        from_: Start date of the range (inclusive)
        to: End date of the range (inclusive)
    """
    from_: date = Field(..., alias="from", description="Start date of the range (inclusive)")
    to: date = Field(..., description="End date of the range (inclusive)")

class Request(BaseModel):
    """
    Request model for the Context Engine API.
    
    This model represents the structure of incoming requests to the Context Engine service.
    It validates all required fields and ensures data integrity before processing. The model
    supports multi-turn conversations with session and conversation tracking, flexible filtering,
    and various response modes.
    
    The request model is the primary interface between clients and the Context Engine service,
    ensuring that all incoming data is properly formatted and validated according to business rules.
    
    Attributes:
        request_id: Unique identifier for this specific request (3-100 characters)
        business_id: Identifier for the business/tenant making the request (3-100 characters)
        user_id: Optional identifier for the user making the request (max 100 characters)
        session_id: Optional identifier for the conversation session (max 100 characters)
        conversation_id: Optional identifier for the specific conversation thread (max 100 characters)
        query: The user's natural language query or question (minimum 3 characters)
        region: Optional geographic region filter (max 100 characters)
        data_type: Optional category of data being queried (general, sales, inventory, marketing, customer, finance)
        metadata: Optional dictionary of additional metadata for the request
        filters: Optional dictionary of filters to apply to data retrieval (supports date_range)
        preferences: Optional dictionary of user preferences for response formatting
        response_mode: Desired format for the response (auto, summary, tabular, chart, raw_json)
        debug: Flag to enable debug information in the response
    
    Example:
        ```python
        request = Request(
            request_id="req_123",
            business_id="acme_corp",
            session_id="session_456",
            query="What were our sales last quarter?",
            data_type="sales",
            filters={"date_range": {"from": "2024-01-01", "to": "2024-03-31"}},
            response_mode="summary"
        )
        ```
    """
    request_id: constr(strip_whitespace=True, min_length=3, max_length=100) = Field(
        ..., 
        description="Unique identifier for this specific request (3-100 characters)"
    )
    business_id: constr(strip_whitespace=True, min_length=3, max_length=100) = Field(
        ..., 
        description="Identifier for the business/tenant making the request (3-100 characters)"
    )
    user_id: Optional[constr(strip_whitespace=True, max_length=100)] = Field(
        None, 
        description="Optional identifier for the user making the request (max 100 characters)"
    )
    session_id: Optional[constr(strip_whitespace=True, max_length=100)] = Field(
        None, 
        description="Optional identifier for the conversation session (max 100 characters)"
    )
    conversation_id: Optional[constr(strip_whitespace=True, max_length=100)] = Field(
        None, 
        description="Optional identifier for the specific conversation thread (max 100 characters)"
    )
    query: constr(strip_whitespace=True, min_length=3) = Field(
        ..., 
        description="The user's natural language query or question (minimum 3 characters)"
    )
    region: Optional[constr(strip_whitespace=True, max_length=100)] = Field(
        None, 
        description="Optional geographic region filter (max 100 characters)"
    )
    data_type: Optional[Literal["general","sales", "inventory", "marketing", "customer", "finance"]] = Field(
        None, 
        description="Optional category of data being queried (general, sales, inventory, marketing, customer, finance)"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default_factory=dict, 
        description="Optional dictionary of additional metadata for the request"
    )
    filters: Optional[Dict[str, Any]] = Field(
        default_factory=dict, 
        description="Optional dictionary of filters to apply to data retrieval (supports date_range with from/to dates)"
    )
    preferences: Optional[Dict[str, Any]] = Field(
        default_factory=dict, 
        description="Optional dictionary of user preferences for response formatting"
    )
    response_mode: Optional[Literal["auto", "summary", "tabular", "chart", "raw_json"]] = Field(
        "auto", 
        description="Desired format for the response: auto (system decides), summary (text summary), tabular (table format), chart (visualization data), raw_json (raw data)"
    )
    debug: Optional[bool] = Field(
        False, 
        description="Flag to enable debug information in the response"
    )

    @field_validator("filters", mode="before")
    def validate_filters(cls, v):
        if "date_range" in v:
            DateRange(**v["date_range"])  # Validate date range format
        return v