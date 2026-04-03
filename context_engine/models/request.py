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

from typing import Optional, Dict, Literal, Any, List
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
    It validates all required fields and ensures data integrity before processing.
    
    Key fields for tool filtering:
    - domain: Business domain (legal, ca, consulting) - determines which tools are available
    - tier: Subscription tier (free, pro, enterprise) - determines tool access level
    
    Attributes:
        request_id: Unique identifier for this specific request
        business_id: Identifier for the business/tenant making the request
        domain: Business domain for tool filtering (legal, ca, consulting, healthcare, all)
        tier: Subscription tier for tool access (free, pro, enterprise)
        user_id: Optional identifier for the user making the request
        session_id: Optional identifier for the conversation session
        conversation_id: Optional identifier for the specific conversation thread
        query: The user's natural language query or question
        region: Optional geographic region filter
        data_type: Optional category of data being queried
        metadata: Optional dictionary of additional metadata
        filters: Optional dictionary of filters to apply
        preferences: Optional dictionary of user preferences
        response_mode: Desired format for the response
        debug: Flag to enable debug information
    """
    request_id: constr(strip_whitespace=True, min_length=3, max_length=100) = Field(
        ..., 
        description="Unique identifier for this specific request"
    )
    business_id: constr(strip_whitespace=True, min_length=3, max_length=100) = Field(
        ..., 
        description="Identifier for the business/tenant making the request"
    )
    domain: Optional[Literal["all", "legal", "ca", "consulting", "healthcare", "food_beverage"]] = Field(
        "all",
        description="Business domain for tool filtering (determines which tools are available)"
    )
    tier: Optional[Literal["free", "pro", "enterprise"]] = Field(
        "free",
        description="Subscription tier for tool access control"
    )
    user_id: Optional[constr(strip_whitespace=True, max_length=100)] = Field(
        None, 
        description="Optional identifier for the user making the request"
    )
    session_id: Optional[constr(strip_whitespace=True, max_length=100)] = Field(
        None, 
        description="Optional identifier for the conversation session"
    )
    conversation_id: Optional[constr(strip_whitespace=True, max_length=100)] = Field(
        None, 
        description="Optional identifier for the specific conversation thread"
    )
    active_tools: Optional[List[str]] = Field(
        None,
        description="Optional list of tool names to execute directly, bypassing LLM tool selection"
    )
    document_filenames: Optional[List[str]] = Field(
        None,
        description="Optional list of user's uploaded document filenames for context-aware tool selection"
    )
    query: constr(strip_whitespace=True, min_length=3) = Field(
        ..., 
        description="The user's natural language query or question"
    )
    region: Optional[constr(strip_whitespace=True, max_length=100)] = Field(
        None, 
        description="Optional geographic region filter"
    )
    data_type: Optional[Literal["general","sales", "inventory", "marketing", "customer", "finance"]] = Field(
        None, 
        description="Optional category of data being queried"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default_factory=dict, 
        description="Optional dictionary of additional metadata"
    )
    filters: Optional[Dict[str, Any]] = Field(
        default_factory=dict, 
        description="Optional dictionary of filters to apply"
    )
    preferences: Optional[Dict[str, Any]] = Field(
        default_factory=dict, 
        description="Optional dictionary of user preferences"
    )
    response_mode: Optional[Literal["auto", "summary", "tabular", "detailed", "raw_json"]] = Field(
        "auto", 
        description="Desired format for the response"
    )
    debug: Optional[bool] = Field(
        False, 
        description="Flag to enable debug information"
    )

    @field_validator("filters", mode="before")
    def validate_filters(cls, v):
        if "date_range" in v:
            DateRange(**v["date_range"])
        return v